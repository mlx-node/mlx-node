//! The stored states' disk tier on the paged fixture: the model's own
//! persistent tier under a temporary cache root, the fixture's fingerprint,
//! and a restart that drops the model and builds a new one over the same
//! namespace reopened.
use super::prefix_reuse::{
    GRID, cold_logits_on, cold_on, cycles, finish, fork, greedy, prompt, reuse_inner, reuse_over,
    speculative_turn, turn,
};
use super::*;
use mlx_core::disk_tier::DiskTierOptions;
use mlx_core::engine::backend::PagedBackend;
use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
use mlx_paged_attn::{
    ColdCacheFingerprint, ColdCacheManager, ColdGroup, ColdSourceReader, ColdStorageMode,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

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

fn is_object_file(name: &str) -> bool {
    name.ends_with(".safetensors") || name.ends_with(".coldseg")
}

/// A cache root for the tier's namespaces and a temporary root that must
/// stay empty.
pub(super) struct Root {
    cache: Temp,
    tmp: Temp,
}

impl Root {
    pub(super) fn new() -> Self {
        Self {
            cache: Temp::new(),
            tmp: Temp::new(),
        }
    }

    /// The persistent tier of a 1 GiB cache under this root.
    fn options(&self) -> DiskTierOptions {
        self.options_of(1 << 30)
    }

    /// The persistent tier of a `bytes` cache under this root.
    fn options_of(&self, bytes: u64) -> DiskTierOptions {
        DiskTierOptions {
            temp_root: Some(self.tmp.0.clone()),
            ..DiskTierOptions::from_load(
                Some(&bytes.to_string()),
                true,
                Some(self.cache.0.to_string_lossy().into_owned()),
            )
            .unwrap()
        }
    }

    /// The bytes of every object file in every namespace.
    fn object_bytes(&self) -> u64 {
        self.namespaces()
            .iter()
            .flat_map(|dir| std::fs::read_dir(dir).unwrap().flatten())
            .filter(|entry| is_object_file(&entry.file_name().to_string_lossy()))
            .map(|entry| entry.metadata().unwrap().len())
            .sum()
    }

    /// The namespace directories under the cache root.
    fn namespaces(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = std::fs::read_dir(&self.cache.0)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect();
        out.sort();
        out
    }

    /// The one namespace directory under the cache root.
    pub(super) fn namespace(&self) -> PathBuf {
        let mut namespaces = self.namespaces();
        assert_eq!(namespaces.len(), 1, "{namespaces:?}");
        namespaces.remove(0)
    }

    /// Populates `namespace` under this root's cache directory with `files`.
    pub(super) fn seed_namespace(&self, namespace: &str, files: &[(String, Vec<u8>)]) {
        let dir = self.cache.0.join(namespace);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in files {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
    }

    fn temp_is_empty(&self) -> bool {
        std::fs::read_dir(&self.tmp.0).unwrap().next().is_none()
    }

    /// The temporary caches under the temporary root.
    fn temp_dirs(&self) -> Vec<PathBuf> {
        std::fs::read_dir(&self.tmp.0)
            .unwrap()
            .flatten()
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with("mlx-node-cache-")
            })
            .map(|entry| entry.path())
            .collect()
    }

    /// The object files of every temporary cache whose names end in
    /// `suffix`.
    fn temp_objects(&self, suffix: &str) -> Vec<PathBuf> {
        self.temp_dirs()
            .iter()
            .flat_map(|dir| std::fs::read_dir(dir).unwrap().flatten())
            .map(|entry| entry.path())
            .filter(|path| path.to_string_lossy().ends_with(suffix))
            .collect()
    }

    /// The tier of a `--no-persist-cache` load: temporary, under this
    /// root's temporary root.
    fn switch_off(&self) -> DiskTierOptions {
        DiskTierOptions {
            temp_root: Some(self.tmp.0.clone()),
            ..DiskTierOptions::from_load(Some("1073741824"), false, None).unwrap()
        }
    }
}

/// The fingerprint a load of the fixture under checkpoint `identity` keys
/// its objects with.
fn fixture_fingerprint(inner: &Inner, identity: &str) -> ColdCacheFingerprint {
    prefix_disk::fingerprint(
        identity,
        None,
        inner.vision.identity(),
        &inner.decoder.config,
        inner.decoder.paged.as_ref().unwrap().layer_kv_pool(),
        inner.decoder.prefill_slice_size(),
        &inner.prefix_states.open,
        inner.decoder.host_prefill_scratch,
        inner.has_mtp,
    )
    .unwrap()
}

/// One open of `inner`'s disk tier of `options` as a load of checkpoint
/// `identity` opens it, its writer queueing `depth` jobs and keeping
/// `reserve` bytes free. A turn of the fixture's own size writes: the
/// minimum lineage is one pass.
fn open_tier_once(
    inner: &mut Inner,
    options: &DiskTierOptions,
    identity: Option<&str>,
    (depth, reserve): (usize, u64),
) {
    mlx_core::disk_tier::TEST_WRITER.with(|writer| writer.set(Some((depth, reserve))));
    inner.open_prefix_disk(options, identity, None);
    mlx_core::disk_tier::TEST_WRITER.with(|writer| writer.set(None));
    if let Some(disk) = inner.disk.as_mut() {
        disk.minimum = GRID;
    }
}

/// One open of `inner`'s disk tier under `root`.
fn open_once(inner: &mut Inner, root: &Root, identity: &str, writer: (usize, u64)) {
    open_tier_once(inner, &root.options(), Some(identity), writer);
}

/// `inner` with the persistent tier of `options` open. The last tier of
/// the same namespace lets go of its lock only when its writer thread
/// exits, after its close returned; until then an open gives a temporary
/// tier, which goes again.
fn on_disk_under(
    mut inner: Inner,
    options: &DiskTierOptions,
    identity: &str,
    writer: (usize, u64),
) -> Inner {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        open_tier_once(&mut inner, options, Some(identity), writer);
        if inner
            .disk
            .as_ref()
            .is_some_and(|disk| disk.tier().persistent)
        {
            return inner;
        }
        inner.disk = None;
        assert!(Instant::now() < deadline, "the namespace stays held");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// `inner` with its disk tier open under `root`.
fn on_disk_with(inner: Inner, root: &Root, identity: &str, writer: (usize, u64)) -> Inner {
    on_disk_under(inner, &root.options(), identity, writer)
}

fn on_disk_as(inner: Inner, root: &Root, identity: &str) -> Inner {
    on_disk_with(inner, root, identity, (8, 0))
}

pub(super) fn on_disk(inner: Inner, root: &Root) -> Inner {
    on_disk_as(inner, root, "fixture")
}

pub(super) fn disk(inner: &Inner) -> &prefix_disk::Disk {
    inner.disk.as_ref().unwrap()
}

fn disk_mut(inner: &mut Inner) -> &mut prefix_disk::Disk {
    inner.disk.as_mut().unwrap()
}

/// The tier's store.
fn store(inner: &Inner) -> Arc<ColdCacheManager> {
    Arc::clone(&disk(inner).tier().manager)
}

/// Everything waiting and copied out lands, due or not: the model thread
/// writes the waiting states newest first, the parker hands the copies
/// over, the store's writer commits them. A test of the delay must not call
/// it.
pub(super) fn settle(inner: &mut Inner) {
    inner.flush_disk(Instant::now() + Duration::from_secs(20));
    assert!(store(inner).drain(Duration::from_secs(20)));
}

/// The model thread's disk pass, again and again, until `until` holds.
fn drive(inner: &mut Inner, until: impl Fn(&Inner) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        inner.step_disk_now();
        if until(inner) {
            return;
        }
        assert!(Instant::now() < deadline, "the disk never got there");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// One drive pass's disk tick, as the scheduler makes it.
fn tick(inner: &mut Inner) {
    inner.tick_state_disk(mlx_core::disk_tier::state_disk::Tick::Poll);
}

/// The entry of the stored state at `depth`.
fn entry_at(inner: &Inner, depth: usize) -> &mlx_core::disk_tier::store::Entry<prefix_state::Cell> {
    inner
        .prefix_states
        .store
        .entries()
        .find(|entry| entry.depth() == depth)
        .unwrap()
}

/// The object files of `group` in every namespace under `root`.
pub(super) fn files(root: &Root, group: &str) -> Vec<PathBuf> {
    let suffix = format!(".{group}.safetensors");
    let mut out: Vec<PathBuf> = root
        .namespaces()
        .iter()
        .flat_map(|dir| std::fs::read_dir(dir).unwrap().flatten())
        .map(|entry| entry.path())
        .filter(|path| path.to_string_lossy().ends_with(&suffix))
        .collect();
    out.sort();
    out
}

fn objects(root: &Root) -> usize {
    root.namespaces()
        .iter()
        .flat_map(|dir| std::fs::read_dir(dir).unwrap().flatten())
        .filter(|entry| is_object_file(&entry.file_name().to_string_lossy()))
        .count()
}

fn count(counter: &std::sync::atomic::AtomicU64) -> u64 {
    counter.load(Ordering::Relaxed)
}

/// The first conversation of a store: a 100-token prompt on sequence 1 (its
/// replay state at row 96) under checkpoint `identity`, written out; the
/// model and its tier are gone after.
fn first_conversation_as(root: &Root, make: &dyn Fn() -> Inner, identity: &str) -> Vec<u32> {
    let mut inner = on_disk_as(make(), root, identity);
    let a = prompt(100, 1);
    assert_eq!(turn(&mut inner, 1, &a).0, 0);
    finish(&mut inner);
    settle(&mut inner);
    a
}

fn first_conversation(root: &Root, make: &dyn Fn() -> Inner) -> Vec<u32> {
    first_conversation_as(root, make, "fixture")
}

fn copy_namespace(from: &Root, to: &Root) {
    let src = from.namespace();
    let dst = to.cache.0.join(src.file_name().unwrap());
    std::fs::create_dir_all(&dst).unwrap();
    for entry in std::fs::read_dir(&src).unwrap().flatten() {
        let name = entry.file_name();
        if is_object_file(&name.to_string_lossy()) {
            std::fs::copy(entry.path(), dst.join(&name)).unwrap();
        }
    }
}

/// The keys of `tokens`' first `blocks` blocks in `group`, as the fixture's
/// plain 32-row passes key them.
fn keys_of(
    inner: &Inner,
    tokens: &[u32],
    group: ColdGroup,
    blocks: usize,
) -> Vec<mlx_paged_attn::ColdCacheKey> {
    let ends = prefix_state::pass_ends(tokens.len(), &[], |_| GRID);
    let keys = prefix_state::pass_keys(tokens, &ends, GRID);
    prefix_disk::chain(
        group,
        fixture_fingerprint(inner, "fixture"),
        tokens,
        &keys,
        0,
        blocks,
    )
}

/// A restarted model takes the state the first model left on disk back at
/// load, on disk only, and resumes a follow-up there: it reports row 96
/// cached, the state has its RAM copy back beside its disk copy, and the
/// turn gives a cold model's logits and greedy steps bit for bit, on a bf16
/// pool and on an int8 pool with the wide head; the store counts no
/// corruption.
/// Mutation: the read stores the cell as a new state in place of giving
/// the entry its RAM copy back → red (the turn finds no RAM copy).
#[test]
fn a_restart_resumes_from_the_disk_state_and_matches_cold() {
    use mlx_core::transformer::KvFormat;
    let _host = memory::scoped_fixture_host();
    let (wide, _) = wide_head_fixture();
    let cases: [(&str, &dyn Fn() -> Inner); 2] = [
        ("bf16", &reuse_inner),
        ("int8", &|| {
            reuse_over(wide_head_inner(wide, KvFormat::Int8))
        }),
    ];
    for (name, make) in cases {
        let root = Root::new();
        let a = first_conversation(&root, make);
        assert_eq!(files(&root, "dflash2_state").len(), 1, "{name}");
        let mut inner = on_disk(make(), &root);
        assert_eq!(count(&inner.telemetry.adopted), 1, "{name}");
        assert!(entry_at(&inner, 96).ram().is_none(), "{name}");
        let b = fork(&a, 98, 110, 2);
        let (cached, logits) = turn(&mut inner, 1, &b);
        assert_eq!(cached, 96, "{name}");
        assert_eq!(count(&inner.telemetry.disk_restored), 1, "{name}");
        let restored = entry_at(&inner, 96);
        assert!(restored.ram().is_some(), "{name}");
        assert!(prefix_state::durable(restored), "{name}");
        let steps = greedy(&mut inner, &logits, 8);
        let (want_logits, want_steps) = cold_on(make(), &b);
        assert_eq!(logits, want_logits, "{name}: first logits");
        assert_eq!(steps, want_steps, "{name}: greedy steps");
        assert_eq!(store(&inner).stats().corruptions, 0, "{name}");
    }
}

/// A restarted model's speculative turn drafts as a cold one: speculation
/// begins at the row restored from disk, the draft history after the
/// prefill is the cold one's bit for bit, and six greedy cycles give the
/// same drafts, kept rows and verify logits.
/// Mutation: the segments are read back in reverse order → red.
/// Mutation: `mtp.restore` drops the waiting rows → red.
#[test]
fn a_restarted_draft_turn_matches_cold() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let a = prompt(100, 1);
    {
        let mut inner = on_disk(reuse_inner(), &root);
        let (_, begun, _) = speculative_turn(&mut inner, &a);
        assert!(begun);
        finish(&mut inner);
        inner.release_scheduled_speculation(1);
        settle(&mut inner);
    }
    assert_eq!(files(&root, "hybrid_draft").len(), 2);
    let mut inner = on_disk(reuse_inner(), &root);
    let b = fork(&a, 98, 104, 2);
    let (cached, begun, logits) = speculative_turn(&mut inner, &b);
    assert_eq!((cached, begun), (96, true));
    let warm = inner.mtp.draft_bits(1).unwrap();
    let mut cold = reuse_inner();
    let (cached, begun, cold_logits) = speculative_turn(&mut cold, &b);
    assert_eq!((cached, begun), (0, true));
    assert_eq!(logits, cold_logits);
    assert_eq!(warm, cold.mtp.draft_bits(1).unwrap());
    assert_eq!(
        cycles(&mut inner, &logits, 6),
        cycles(&mut cold, &cold_logits, 6)
    );
}

/// A state object cut short, one with a flipped payload byte and one of
/// another checkpoint under this state's name are each refused: the
/// restarted turn prefills as a cold one and the file is gone.
/// Mutation: the sidecar read skips its fingerprint comparison → red (the
/// other checkpoint's state is taken, 96 cached, the file stays).
#[test]
fn a_corrupt_or_foreign_state_is_refused_and_removed() {
    let _host = memory::scoped_fixture_host();
    let template = Root::new();
    let a = first_conversation(&template, &reuse_inner);
    let b = fork(&a, 98, 110, 2);
    let want_logits = cold_logits_on(reuse_inner(), &b);
    for case in ["truncated", "checksum", "identity"] {
        let root = Root::new();
        copy_namespace(&template, &root);
        let state = files(&root, "dflash2_state").remove(0);
        let mut bytes = std::fs::read(&state).unwrap();
        match case {
            "truncated" => bytes.truncate(bytes.len() / 2),
            "checksum" => {
                let last = bytes.len() - 1;
                bytes[last] ^= 0x40;
            }
            _ => {
                let other = Root::new();
                first_conversation_as(&other, &reuse_inner, "another checkpoint");
                bytes = std::fs::read(files(&other, "dflash2_state").remove(0)).unwrap();
            }
        }
        std::fs::write(&state, &bytes).unwrap();
        let mut inner = on_disk(reuse_inner(), &root);
        let (cached, logits) = turn(&mut inner, 1, &b);
        assert_eq!(cached, 0, "{case}");
        assert_eq!(count(&inner.telemetry.disk_restored), 0, "{case}");
        assert!(!state.exists(), "{case}: the refused object is removed");
        assert_eq!(logits, want_logits, "{case}");
    }
}

/// Turns never wait for the disk: with the copies held, two turns run and
/// end, their states wait for their delay, nothing is written.
/// Mutation: a turn's end flushes the waiting states → red.
#[test]
fn a_turn_never_waits_for_the_writer() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    disk(&inner).hold(true);
    let started = Instant::now();
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    turn(&mut inner, 2, &prompt(100, 2));
    finish(&mut inner);
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "{:?}",
        started.elapsed()
    );
    assert!(count(&inner.telemetry.owed) > 0);
    assert_eq!(objects(&root), 0);
    disk(&inner).hold(false);
    settle(&mut inner);
    assert_eq!(files(&root, "dflash2_state").len(), 2);
}

/// States share the tier's one quota with their chains: a state is
/// refused only when the tier cannot hold it, not past a share of its own.
/// The tier holds one conversation (one block, no draft head) and half a
/// state more; the state takes more than a quarter of it and lands.
/// Mutation: a quarter of the quota for states → red (the state is
/// refused).
#[test]
fn states_share_the_tier_quota() {
    let _storage_mode = StorageModeGuard::set(ColdStorageMode::PerObject);
    let _host = memory::scoped_fixture_host();
    let without_head = || {
        let mut inner = reuse_inner();
        inner.has_mtp = false;
        inner
    };
    let tokens = prompt(40, 1);
    let (unit, state) = {
        let root = Root::new();
        let mut inner = on_disk(without_head(), &root);
        turn(&mut inner, 1, &tokens);
        finish(&mut inner);
        settle(&mut inner);
        let cells = files(&root, "dflash2_state");
        assert_eq!(cells.len(), 1);
        (
            store(&inner).total_bytes(),
            std::fs::metadata(&cells[0]).unwrap().len(),
        )
    };
    let quota = unit + state / 2;
    assert!(quota / 4 < state, "{quota} {state}");
    let root = Root::new();
    let mut inner = on_disk_under(without_head(), &root.options_of(quota), "fixture", (8, 0));
    turn(&mut inner, 1, &tokens);
    finish(&mut inner);
    settle(&mut inner);
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    assert_eq!(count(&inner.telemetry.refused), 0);
    assert_eq!(count(&inner.telemetry.durable), 1);
}

/// A block or segment that finds no writer slot stays first in line: with
/// a one-slot writer queue and a single try per offer, the copies of a
/// conversation's chain keep coming back, and still the whole chain and its
/// state land.
/// Mutation: an object that finds no slot is dropped → red (the chain has
/// a hole, the state never lands).
#[test]
fn a_copy_that_finds_no_writer_slot_stays_in_line() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (1, 0));
    disk(&inner).set_slot_wait(Duration::ZERO);
    disk(&inner).hold(true);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    disk(&inner).hold(false);
    settle(&mut inner);
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    assert_eq!(count(&inner.telemetry.durable), 1);
    assert_eq!(count(&inner.telemetry.owed), 0);
}

/// After a command reset the next turn prefills the purged prefix again
/// although its state is on disk; a later turn restores it.
/// Mutation: the reset leaves the disk on for the next turn → red (96
/// cached).
#[test]
fn a_reset_does_not_restore_from_disk_next() {
    use mlx_core::engine::backend::ResetScope;
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let a = first_conversation(&root, &reuse_inner);
    let mut inner = on_disk(reuse_inner(), &root);
    inner.reset_caches(ResetScope::Command).unwrap();
    let b = fork(&a, 98, 110, 2);
    assert_eq!(turn(&mut inner, 1, &b).0, 0);
    finish(&mut inner);
    inner.reset_caches(ResetScope::Command).unwrap();
    assert_eq!(turn(&mut inner, 1, &prompt(60, 5)).0, 0);
    finish(&mut inner);
    assert_eq!(turn(&mut inner, 1, &b).0, 96);
    assert_eq!(count(&inner.telemetry.disk_restored), 1);
}

/// The fingerprint binds what changes a state's bits: the checkpoint, the
/// prefill window, the draft head, the assistant opening, the scratch that
/// halves the passes; the same load gives the same one.
/// Mutation: the window is left out → red.
#[test]
fn the_fingerprint_binds_the_math() {
    let _host = memory::scoped_fixture_host();
    let inner = reuse_inner();
    let config = &inner.decoder.config;
    let pool = inner.decoder.paged.as_ref().unwrap().layer_kv_pool();
    let of = |identity: &str,
              vision: Option<&str>,
              window: usize,
              open: &[u32],
              scratch: Option<u64>,
              head: bool| {
        prefix_disk::fingerprint(
            identity, None, vision, config, pool, window, open, scratch, head,
        )
        .unwrap()
    };
    let base = of("a", None, 32, &[], None, true);
    assert_eq!(base, of("a", None, 32, &[], None, true));
    assert_eq!(base, fixture_fingerprint(&inner, "a"));
    let vision_a = of("a", Some("vision-a"), 32, &[], None, true);
    for (name, other) in [
        ("checkpoint", of("b", None, 32, &[], None, true)),
        ("vision", vision_a),
        ("window", of("a", None, 64, &[], None, true)),
        ("opening", of("a", None, 32, &[62, 63], None, true)),
        ("scratch", of("a", None, 32, &[], Some(1 << 20), true)),
        ("head", of("a", None, 32, &[], None, false)),
    ] {
        assert_ne!(base, other, "{name}");
    }
    assert_ne!(
        vision_a,
        of("a", Some("vision-b"), 32, &[], None, true),
        "distinct vision identities must produce distinct disk fingerprints"
    );
}

/// A restarted model finds its states in its own namespace directory, the
/// first 32 hex digits of its fingerprint under the cache root; a load of
/// another checkpoint opens another directory and finds nothing.
/// Mutation: the namespace is a constant → red.
#[test]
fn a_restart_restores_from_the_models_own_directory() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let a = first_conversation(&root, &reuse_inner);
    let own = root
        .cache
        .0
        .join(&fixture_fingerprint(&reuse_inner(), "fixture").to_hex()[..32]);
    assert_eq!(root.namespaces(), vec![own.clone()]);
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    let b = fork(&a, 98, 110, 2);
    {
        let mut inner = on_disk(reuse_inner(), &root);
        assert_eq!(disk(&inner).tier().dir(), own);
        assert_eq!(turn(&mut inner, 1, &b).0, 96);
    }
    let mut other = on_disk_as(reuse_inner(), &root, "another checkpoint");
    assert_ne!(disk(&other).tier().dir(), own);
    assert_eq!(turn(&mut other, 1, &b).0, 0);
    assert_eq!(count(&other.telemetry.disk_restored), 0);
    assert!(root.temp_is_empty());
}

/// A second load whose namespace another load holds keeps a temporary
/// cache, not none.
/// Mutation: the open keeps no disk when the tier is temporary → red.
#[test]
fn a_held_namespace_keeps_a_temporary_cache() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let first = on_disk(reuse_inner(), &root);
    let mut second = reuse_inner();
    open_once(&mut second, &root, "fixture", (8, 0));
    assert!(second.disk.is_some());
    assert!(!disk(&second).tier().persistent);
    assert_eq!(root.temp_dirs().len(), 1);
    assert_eq!(count(&second.telemetry.disk_enabled), 2);
    assert_eq!(root.namespaces().len(), 1);
    drop(second);
    assert!(root.temp_is_empty());
    drop(first);
}

/// The disk plan follows `--max-cache-disk` alone: on unless it is 0. The
/// persistence switch (the load's own option over `MLX_PERSIST_PAGED_CACHE`)
/// and the GGUF identity decide whether the tier is persistent, and
/// `--cache-dir` needs the switch. A persistent open writes the
/// conversation into its namespace; a temporary one (switch off, or no
/// identity) opens one temporary cache, writes nothing without memory
/// demand and makes no namespace.
/// What every host does (`persistPagedCache: { byDefault: true }`, written
/// to `MLX_PERSIST_PAGED_CACHE` before any load) gives a GGUF Flash Next
/// load with no option of its own ("env on") a persistent tier of automatic
/// size that opens, never a silent temporary one: its namespace under the
/// cache root, nothing in the temporary root. The cache root stands in for
/// `~/.cache/mlx-node/prefix-cache`, which a test build never reads.
/// Mutation: the plan's switch ignores `--max-cache-disk` → red.
/// Mutation: the plan does not read the switch's environment value → red.
#[test]
fn the_switch_decides_the_tier() {
    let with = |cache_disk: Option<&str>, persist: Option<bool>, cache_dir: Option<&str>| {
        Qwen4ExpLoadOptions {
            cache_disk: cache_disk.map(str::to_string),
            persist_paged_cache: persist,
            cache_dir: cache_dir.map(str::to_string),
            ..Default::default()
        }
    };
    let plain = Qwen4ExpLoadOptions::default();
    for (name, options, env, on, persistent) in [
        ("env on", &plain, Some("1"), true, true),
        ("env unset", &plain, None, true, false),
        ("env off", &plain, Some("0"), true, false),
        (
            "option off",
            &with(None, Some(false), None),
            Some("1"),
            true,
            false,
        ),
        (
            "option on",
            &with(None, Some(true), None),
            Some("0"),
            true,
            true,
        ),
        (
            "size 0",
            &with(Some("0"), None, None),
            Some("1"),
            false,
            false,
        ),
    ] {
        let (tier, plan) = disk_plan("Qwen4Exp", options, env).unwrap();
        assert_eq!(plan, on, "{name}");
        assert_eq!(tier.persistent, persistent, "{name}");
        if name == "env on" {
            assert_eq!(tier.cache_disk, mlx_core::disk_tier::CacheDisk::Auto);
        }
    }
    let error = disk_plan("Qwen4Exp", &with(None, None, Some("/x")), None)
        .err()
        .unwrap();
    assert!(
        error.reason.starts_with("Qwen4Exp load: --cache-dir needs"),
        "{}",
        error.reason
    );

    let _host = memory::scoped_fixture_host();
    for (env, identity, persistent) in [
        (Some("1"), Some("fixture"), true),
        (Some("0"), Some("fixture"), false),
        (None, Some("fixture"), false),
        (Some("1"), None, false),
    ] {
        let case = format!("{env:?} {identity:?}");
        let root = Root::new();
        let switch = env == Some("1");
        let cache_dir = switch.then(|| root.cache.0.to_string_lossy().into_owned());
        let options = with(Some("1073741824"), None, cache_dir.as_deref());
        let (mut tier, plan) = disk_plan("Qwen4Exp", &options, env).unwrap();
        assert!(plan, "{case}");
        assert_eq!(tier.persistent, switch, "{case}");
        tier.temp_root = Some(root.tmp.0.clone());
        let mut inner = reuse_inner();
        open_tier_once(&mut inner, &tier, identity, (8, 0));
        assert!(inner.disk.is_some(), "{case}");
        assert_eq!(disk(&inner).tier().persistent, persistent, "{case}");
        turn(&mut inner, 1, &prompt(100, 1));
        finish(&mut inner);
        settle(&mut inner);
        assert_eq!(objects(&root) > 0, persistent, "{case}");
        assert_eq!(root.namespaces().is_empty(), !persistent, "{case}");
        assert_eq!(root.temp_is_empty(), persistent, "{case}");
        assert_eq!(root.temp_dirs().len(), usize::from(!persistent), "{case}");
        assert!(root.temp_objects(".safetensors").is_empty(), "{case}");
        assert!(root.temp_objects(".coldseg").is_empty(), "{case}");
        assert_eq!(
            count(&inner.telemetry.disk_enabled),
            if persistent { 1 } else { 2 },
            "{case}"
        );
    }
}

/// The napi object outlives a dispose until V8 collects it: the closer
/// handle it keeps does not hold the waiting states, the copies or the tier,
/// and neither do the wakes, the load's or the writer's after a landing.
/// Mutation: the handle keeps the closer alive → red. Mutation: the
/// writer's landing wake holds the closer → red.
#[test]
fn a_dispose_frees_what_the_closer_reaches() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let (woke, _wakes) = std::sync::mpsc::channel::<()>();
    disk(&inner)
        .closer()
        .upgrade()
        .unwrap()
        .set_wake(Arc::new(move || {
            let _ = woke.send(());
        }));
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    assert_eq!(count(&inner.telemetry.waiting), 1);
    let handle = inner.disk.as_ref().map(prefix_disk::Disk::closer).unwrap();
    let tier = Arc::downgrade(disk(&inner).tier());
    inner.disk = None;
    assert!(handle.upgrade().is_none(), "the handle keeps the closer");
    assert!(tier.upgrade().is_none(), "the tier outlives the dispose");
}

/// A dispose keeps what a running turn handed the writer: with the writer
/// stalled behind one state write, a turn's block copies wait in its queue,
/// and dropping the model's disk still lands them.
/// Mutation: the drop closes the tier at once → red (the blocks are lost).
#[test]
fn dispose_keeps_what_the_writer_holds() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (64, 0));
    let manager = store(&inner);
    let release = stall_writer(&inner);
    let kv = queued_behind_a_stall(&mut inner, &prompt(100, 1));
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        let _ = release.send(());
    });
    inner.disk = None;
    releaser.join().unwrap();
    drop(manager);
    let again = on_disk(reuse_inner(), &root);
    let reopened = store(&again);
    assert!(
        kv.iter().all(|key| reopened.contains(key)),
        "the blocks the writer held are not on disk"
    );
}

/// Stalls `inner`'s tier writer behind one tracked state write until the
/// returned sender sends (or 10 s pass): every copy queued after it waits.
fn stall_writer(inner: &Inner) -> std::sync::mpsc::Sender<()> {
    use mlx_paged_attn::{
        ColdCacheKey, ColdStateLabel, ColdStateLayout, ColdStateObject, MakeRoom,
    };
    let manager = store(inner);
    let (entered, stalled) = std::sync::mpsc::channel::<()>();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let released = std::sync::Mutex::new(Some(released));
    manager.set_landing_wake(Some(Arc::new(move || {
        let _ = entered.send(());
        let released = released.lock().unwrap().take();
        if let Some(released) = released {
            let _ = released.recv_timeout(Duration::from_secs(10));
        }
    })));
    let tokens: Vec<u32> = (0..16).collect();
    let fingerprint = disk(inner).tier().state_fingerprint;
    let (done, _landed) = std::sync::mpsc::channel();
    manager
        .enqueue_state(
            ColdStateObject {
                key: ColdCacheKey::chain(
                    ColdGroup::DFlash2State,
                    fingerprint,
                    None,
                    &tokens,
                    &[],
                    0,
                    0,
                ),
                fingerprint,
                layout: ColdStateLayout {
                    boundary_tokens: 16,
                    spans: vec![96, 64],
                    geometry: "gdn 1 3 14 2 4 3\n".to_string(),
                },
                label: ColdStateLabel {
                    tokens,
                    extra_keys: Vec::new(),
                    salt: 0,
                    last_used: 1,
                    checkpoint: false,
                },
                payload: vec![7u8; 160],
            },
            MakeRoom::Evict,
            done,
        )
        .unwrap();
    stalled.recv_timeout(Duration::from_secs(20)).unwrap();
    release
}

/// `tokens`' turn on sequence 1 with its block copies handed to a stalled
/// writer: their keys, none of them on disk yet.
fn queued_behind_a_stall(inner: &mut Inner, tokens: &[u32]) -> Vec<mlx_paged_attn::ColdCacheKey> {
    turn(inner, 1, tokens);
    let deadline = Instant::now() + Duration::from_secs(20);
    while count(&inner.telemetry.owed) > 0 {
        assert!(
            Instant::now() < deadline,
            "the copies never reached the writer"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let kv = keys_of(inner, tokens, ColdGroup::Kv, 3);
    assert!(kv.iter().all(|key| !store(inner).contains(key)));
    kv
}

/// A reopen under a lower `cacheDisk` than the last process had trims the
/// store to the new limit at once, before any write and before it takes
/// any state back: the index and the files on disk are inside it, every
/// state it took back has its object and whole chain, and a follow-up
/// gives a cold model's logits.
/// Mutation: the open trims only after it took the states back → red (a
/// state whose chain the trim broke came back).
#[test]
fn a_reopen_under_a_lower_quota_trims_at_once() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let a = first_conversation(&root, &reuse_inner);
    let before = root.object_bytes();
    let limit = before - 1;
    assert!(limit > 0, "{before}");
    let inner = on_disk_under(reuse_inner(), &root.options_of(limit), "fixture", (8, 0));
    assert!(disk(&inner).tier().persistent);
    let indexed = store(&inner).total_bytes();
    assert!(indexed <= limit, "{indexed} indexed over the {limit} limit");
    let on_disk = root.object_bytes();
    assert!(
        on_disk <= limit,
        "{on_disk} on disk over the {limit} limit (was {before})"
    );
    assert!(on_disk > 0, "the trim takes only what is over the limit");
    let manager = store(&inner);
    let adapter = inner.decoder.paged.as_ref().unwrap();
    for entry in inner.prefix_states.store.entries() {
        let copy = entry.disk().unwrap();
        assert!(manager.contains_in(&copy.key, ColdGroup::DFlash2State));
        assert!(
            disk(&inner)
                .chain_whole(
                    entry.tokens(),
                    entry.extra_keys(),
                    entry.salt(),
                    entry.depth(),
                    adapter,
                    Some(GRID),
                )
                .is_some(),
            "a state the trim broke came back"
        );
    }
    let mut inner = inner;
    let b = fork(&a, 98, 110, 2);
    let (_, logits) = turn(&mut inner, 1, &b);
    assert_eq!(logits, cold_logits_on(reuse_inner(), &b));
}

/// Overlapping closes share one outcome: a close that comes while another
/// drains waits for it and never reports true before the copies queued
/// ahead of it are on disk, it does not cut the running close's deadline
/// short, and a close after both gives the same outcome.
/// Mutation: every close runs on its own → red.
#[test]
fn overlapping_closes_share_one_outcome() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (64, 0));
    let manager = store(&inner);
    let release = stall_writer(&inner);
    let kv = queued_behind_a_stall(&mut inner, &prompt(100, 1));
    let closer = disk(&inner).closer().upgrade().unwrap();
    let first = {
        let closer = Arc::clone(&closer);
        std::thread::spawn(move || closer.close(Instant::now() + Duration::from_secs(20)))
    };
    let wait_start = Instant::now();
    while !closer.is_close_started() {
        assert!(
            wait_start.elapsed() < Duration::from_secs(5),
            "first closer did not claim ownership in time"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let second = closer.close(Instant::now() + Duration::from_millis(80));
    let landed = kv.iter().all(|key| manager.contains(key));
    assert!(!landed, "the writer is stalled");
    assert!(!second, "a close reported true before its copies landed");
    release.send(()).unwrap();
    let first = first.join().unwrap();
    assert!(
        kv.iter().all(|key| manager.contains(key)),
        "the copies queued before the closes are lost"
    );
    assert!(first, "the running close missed its deadline");
    assert!(closer.close(Instant::now() + Duration::from_secs(1)));
    assert_eq!(count(&inner.telemetry.disk_enabled), 0);
}

/// A `closeCache` that comes while a dispose closes the tier gets the
/// dispose's outcome: with the writer stalled past the dispose's 2 s the
/// copies are lost, and it reports false, never true.
/// Mutation: every close runs on its own → red.
#[test]
fn close_cache_during_a_dispose_shares_its_outcome() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (64, 0));
    disk(&inner).set_slot_wait(Duration::from_millis(250));
    let manager = store(&inner);
    let release = stall_writer(&inner);
    let kv = queued_behind_a_stall(&mut inner, &prompt(100, 1));
    let closer = disk(&inner).closer().upgrade().unwrap();
    let late = std::thread::spawn(move || {
        let wait_start = Instant::now();
        while !closer.is_close_started() {
            assert!(
                wait_start.elapsed() < Duration::from_secs(5),
                "dispose closer did not claim ownership in time"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        closer.close(Instant::now() + Duration::from_secs(20))
    });
    inner.disk = None;
    let _ = release.send(());
    let reported = late.join().unwrap();
    let landed = kv.iter().all(|key| manager.contains(key));
    assert!(
        !reported || landed,
        "closeCache reported true and its copies are not on disk"
    );
    assert!(!reported, "the dispose's close missed its deadline");
}

/// A `closeCache` that is waiting for the model thread when a dispose comes
/// gets false when the dispose's 2 s leave a state unwritten, even though
/// the writer then drains everything it was handed: with the writer stalled,
/// the dispose writes the newer of two waiting states and runs out of time
/// for the older one.
/// Mutation: the close ignores the model thread's flush and the parker's
/// hand-over → red (true with a state unwritten).
#[test]
fn close_cache_before_a_dispose_reports_a_state_left_unwritten() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (64, 0));
    disk(&inner).set_slot_wait(Duration::from_millis(150));
    let prompts = [prompt(100, 1), prompt(100, 2)];
    for (seq, tokens) in [1, 2].into_iter().zip(&prompts) {
        turn(&mut inner, seq, tokens);
        finish(&mut inner);
    }
    assert_eq!(count(&inner.telemetry.waiting), 2);
    let older = keys_of(&inner, &prompts[0], ColdGroup::DFlash2State, 3)[2];
    let manager = store(&inner);
    let release = stall_writer(&inner);
    let (woke, wakes) = std::sync::mpsc::channel::<()>();
    let closer = disk(&inner).closer().upgrade().unwrap();
    closer.set_wake(Arc::new(move || {
        let _ = woke.send(());
    }));
    let closing = std::thread::spawn(move || closer.close(Instant::now() + Duration::from_secs(4)));
    wakes.recv_timeout(Duration::from_secs(5)).unwrap();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(350));
        let _ = release.send(());
    });
    drop(inner);
    releaser.join().unwrap();
    let reported = closing.join().unwrap();
    assert!(
        !manager.contains_in(&older, ColdGroup::DFlash2State),
        "the dispose wrote the older state"
    );
    assert!(
        !reported,
        "closeCache reported true with a waiting state unwritten"
    );
}

/// A state write that fails for anything but room stops the tier: it takes
/// no write after, and the turn's row reads `off`, as Qwen3.5 reports it.
/// Mutation: the mode ignores whether the tier still takes writes → red.
#[cfg(unix)]
#[test]
fn a_failed_state_write_turns_the_mode_off() {
    use std::os::unix::fs::PermissionsExt;
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    disk_mut(&mut inner).delay = Duration::ZERO;
    let handle = disk(&inner).tier_handle();
    assert_eq!(inner.telemetry.mode(&handle), 1);
    let namespace = root.namespace();
    std::fs::set_permissions(&namespace, std::fs::Permissions::from_mode(0o555)).unwrap();
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    drive(&mut inner, |inner| disk(inner).idle());
    std::fs::set_permissions(&namespace, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(!disk(&inner).tier().is_open());
    assert_eq!(count(&inner.telemetry.disk_enabled), 1);
    assert_eq!(inner.telemetry.mode(&handle), 0);
}

/// After `closeCache` this process removes nothing from the directory it let
/// go of: a turn over a state on disk only whose chain lost a block drops
/// the state from the store and leaves its object where it is.
/// Mutation: a removal does not ask whether the tier still holds its
/// directory → red (the object is gone).
#[test]
fn a_closed_tier_removes_nothing() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let a = first_conversation(&root, &reuse_inner);
    let mut inner = on_disk(reuse_inner(), &root);
    assert_eq!(count(&inner.telemetry.adopted), 1);
    let kv = keys_of(&inner, &a, ColdGroup::Kv, 3);
    assert!(store(&inner).remove(&kv[1]));
    let closer = disk(&inner).closer().upgrade().unwrap();
    assert!(closer.close(Instant::now() + Duration::from_secs(5)));
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    let (cached, _) = turn(&mut inner, 1, &fork(&a, 98, 110, 2));
    finish(&mut inner);
    assert_eq!(cached, 0);
    assert_eq!(count(&inner.telemetry.dropped_chain), 1);
    assert_eq!(
        files(&root, "dflash2_state").len(),
        1,
        "a closed tier removed an object"
    );
}

/// The model thread never measures the cache root (a measure can remove
/// another cache's whole directory): a state write hands the measure to the
/// parker thread.
/// Mutation: the write measures on the model thread → red.
#[test]
fn a_state_write_measures_the_root_off_the_model_thread() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    disk_mut(&mut inner).delay = Duration::ZERO;
    mlx_core::disk_tier::MEASURES.with(|count| count.set(0));
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    drive(&mut inner, |_| files(&root, "dflash2_state").len() == 1);
    assert_eq!(
        mlx_core::disk_tier::MEASURES.with(std::cell::Cell::get),
        0,
        "the model thread measured the cache root"
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while disk(&inner).measured() == 0 {
        assert!(Instant::now() < deadline, "the parker never measured");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A turn whose lineage is under the minimum queues no state and copies no
/// block; one at the minimum writes. A load's minimum is Splash's 2,048.
/// Mutation: `start` without the minimum check → red (the blocks are
/// copied).
#[test]
fn a_state_under_2048_tokens_is_not_parked() {
    assert_eq!(prefix_disk::MINIMUM_ROWS, 2048);
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    {
        let mut inner = reuse_inner();
        mlx_core::disk_tier::TEST_WRITER.with(|writer| writer.set(Some((8, 0))));
        inner.open_prefix_disk(&root.options(), Some("fixture"), None);
        mlx_core::disk_tier::TEST_WRITER.with(|writer| writer.set(None));
        assert_eq!(disk(&inner).minimum, prefix_disk::MINIMUM_ROWS);
    }
    let mut inner = on_disk(reuse_inner(), &root);
    disk_mut(&mut inner).minimum = 128;
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    assert_eq!(disk(&inner).encoded, 0);
    assert_eq!(count(&inner.telemetry.waiting), 0);
    assert_eq!(count(&inner.telemetry.owed), 0);
    settle(&mut inner);
    assert_eq!(objects(&root), 0);
    disk_mut(&mut inner).minimum = 96;
    turn(&mut inner, 2, &prompt(100, 2));
    finish(&mut inner);
    settle(&mut inner);
    assert_eq!(disk(&inner).encoded, 1);
    assert_eq!(files(&root, "dflash2_state").len(), 1);
}

/// A temporary tier writes nothing while memory drops no state; once it
/// does, the next conversation's chain and state go to the temporary cache,
/// and the state, its RAM copy dropped, comes back from it in the same
/// process, as a cold prefill would give it.
/// Mutation: a temporary tier copies without demand → red.
#[test]
fn a_temporary_tier_writes_only_on_demand() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = reuse_inner();
    open_tier_once(&mut inner, &root.switch_off(), Some("fixture"), (8, 0));
    assert!(!disk(&inner).tier().persistent);
    disk_mut(&mut inner).delay = Duration::ZERO;
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    for _ in 0..5 {
        inner.step_disk_now();
    }
    assert!(store(&inner).drain(Duration::from_secs(20)));
    assert!(root.temp_objects(".safetensors").is_empty());
    assert!(root.temp_objects(".coldseg").is_empty());
    assert_eq!(disk(&inner).encoded, 0);
    inner.prefix_states.counters.dropped_memory += 1;
    let a = prompt(100, 2);
    turn(&mut inner, 2, &a);
    finish(&mut inner);
    let durable = |inner: &Inner| {
        inner.prefix_states.store.entries().any(|entry| {
            entry.tokens() == &a[..96]
                && entry
                    .disk()
                    .is_some_and(|copy| copy.landed && !copy.chain_owed)
        })
    };
    drive(&mut inner, durable);
    assert!(!root.temp_objects(".dflash2_state.safetensors").is_empty());
    let ids: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .map(|entry| (entry.id(), prefix_state::durable(entry)))
        .collect();
    for (id, kept) in ids {
        if kept {
            inner.prefix_states.store.drop_ram(id);
        } else {
            inner.prefix_states.store.remove(id);
        }
    }
    let b = fork(&a, 98, 110, 3);
    let (cached, logits) = turn(&mut inner, 3, &b);
    assert_eq!(cached, 96);
    assert_eq!(count(&inner.telemetry.disk_restored), 1);
    assert_eq!(logits, cold_logits_on(reuse_inner(), &b));
}

/// `closeCache` on a temporary tier writes nothing and removes its
/// directory: a state waiting under demand with the whole delay ahead is
/// never encoded.
/// Mutation: the close leaves a temporary tier open → red (the directory
/// stays).
#[test]
fn a_temporary_cache_goes_at_close() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = reuse_inner();
    open_tier_once(&mut inner, &root.switch_off(), Some("fixture"), (8, 0));
    inner.prefix_states.counters.dropped_memory += 1;
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    assert_eq!(count(&inner.telemetry.waiting), 1);
    assert_eq!(root.temp_dirs().len(), 1);
    let closer = disk(&inner).closer().upgrade().unwrap();
    assert!(closer.close(Instant::now() + Duration::from_secs(5)));
    assert!(root.temp_dirs().is_empty());
    assert_eq!(disk(&inner).encoded, 0);
    assert_eq!(count(&inner.telemetry.disk_enabled), 0);
}

/// An array's shape and bits; `None` for an absent one.
fn array_bits(array: Option<&MxArray>) -> Option<(Vec<i64>, Vec<u8>)> {
    let array = array?;
    let shape = (0..array.ndim().unwrap())
        .map(|axis| array.shape_at(axis).unwrap())
        .collect();
    let bits = match array.dtype().unwrap() {
        mlx_core::array::DType::Float32 => array
            .to_float32()
            .unwrap()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        mlx_core::array::DType::Int8 => array
            .to_int8()
            .unwrap()
            .iter()
            .map(|&value| value as u8)
            .collect(),
        _ => array
            .to_uint16_native()
            .unwrap()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    };
    Some((shape, bits))
}

/// What a state record holds of `cell`, bit for bit: the grid, each layer's
/// indexer blocks and arrays, the draft's waiting rows and seed.
type RecordBits = (usize, Vec<usize>, Vec<Option<(Vec<i64>, Vec<u8>)>>);

fn record_bits(cell: &prefix_state::Cell) -> RecordBits {
    let mut arrays = Vec::new();
    for layer in &cell.layers {
        arrays.push(array_bits(layer.conv.as_ref()));
        match layer.recurrent.as_ref() {
            None => arrays.extend([None, None]),
            Some(prefix_state::RecurrentCell::F32(arr)) => {
                arrays.extend([array_bits(Some(arr)), None]);
            }
            Some(prefix_state::RecurrentCell::Int8 { codes, scales }) => {
                arrays.extend([array_bits(Some(codes)), array_bits(Some(scales))]);
            }
        }
        arrays.push(array_bits(layer.ple_conv.as_ref()));
    }
    if let Some(draft) = &cell.draft {
        arrays.push(array_bits(draft.waiting.as_ref()));
        arrays.push(array_bits(Some(&draft.seed)));
    }
    let blocks = cell.layers.iter().map(|layer| layer.index_blocks).collect();
    (cell.grid, blocks, arrays)
}

fn clone_layers(cell: &prefix_state::Cell) -> Vec<prefix_state::LayerCell> {
    cell.layers
        .iter()
        .map(|layer| prefix_state::LayerCell {
            conv: layer.conv.clone(),
            recurrent: layer.recurrent.clone(),
            ple_conv: layer.ple_conv.clone(),
            index_blocks: layer.index_blocks,
        })
        .collect()
}

/// Every state record is one fixed span: a state and a smaller one encoded
/// one after the other into one buffer leave it as the smaller one in a
/// fresh buffer, each decodes to its own arrays bit for bit, and a buffer
/// one byte short of a state takes nothing.
/// Mutation: no zeros after the last array → red (the reused buffer keeps
/// the larger state's tail).
#[test]
fn a_state_record_has_one_fixed_span() {
    let _host = memory::scoped_fixture_host();
    let mut inner = reuse_inner();
    assert!(inner.has_mtp);
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    let store = &inner.prefix_states.store;
    let cell = store
        .entries()
        .find(|entry| entry.depth() == 96)
        .and_then(|entry| entry.ram())
        .unwrap();
    let draft = cell.draft.as_ref().unwrap();
    assert!(draft.waiting.is_some());
    let smaller = prefix_state::Cell {
        grid: cell.grid,
        layers: clone_layers(cell),
        draft: Some(prefix_state::DraftCell {
            segments: Vec::new(),
            waiting: None,
            seed: draft.seed.clone(),
        }),
        is_media: false,
        rope_delta: 0,
        media_digests: Vec::new(),
        media_prompt_len: 0,
        media_splits_image: false,
    };
    let span = memory::encoded_state_bytes(&inner.decoder.config, true) as usize;
    let (large, small) = (
        prefix_disk::encoded_len(cell),
        prefix_disk::encoded_len(&smaller),
    );
    assert!(small < large && large <= span, "{small} {large} {span}");
    let mut reused = vec![0u8; span];
    assert!(prefix_disk::encode_cell_into(cell, &mut reused).unwrap());
    let larger = reused.clone();
    assert!(prefix_disk::encode_cell_into(&smaller, &mut reused).unwrap());
    let mut fresh = vec![0u8; span];
    assert!(prefix_disk::encode_cell_into(&smaller, &mut fresh).unwrap());
    assert!(
        reused == fresh,
        "the reused buffer keeps bytes of the last state"
    );
    let layers = cell.layers.len();
    for (bytes, want) in [(&larger, cell), (&fresh, &smaller)] {
        let got = prefix_disk::decode_cell(bytes, layers, true, Vec::new()).unwrap();
        assert!(record_bits(&got) == record_bits(want));
    }
    let mut short = vec![0u8; large - 1];
    assert!(!prefix_disk::encode_cell_into(cell, &mut short).unwrap());
    let mut exact = vec![0u8; large];
    assert!(prefix_disk::encode_cell_into(cell, &mut exact).unwrap());
}

/// One staging buffer: with the writer stalled, four lanes end their turns
/// with their states due and only the first is encoded; the others wait.
/// Released, every state lands in publication order, each one record of the
/// load's fixed span.
/// Mutation: a write takes a buffer of its own while the lane's is out →
/// red.
#[test]
fn one_staging_buffer_serves_every_lane() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (64, 0));
    disk_mut(&mut inner).delay = Duration::ZERO;
    let release = stall_writer(&inner);
    let lanes = mlx_core::models::qwen4_exp::LANES as u32;
    let prompts: Vec<Vec<u32>> = (1..=lanes).map(|seq| prompt(70, seq)).collect();
    for (seq, tokens) in (1..=lanes).zip(&prompts) {
        turn(&mut inner, seq, tokens);
        inner.finalize_paged_turn(false, 0);
    }
    assert_eq!(disk(&inner).encoded, 1);
    assert_eq!(count(&inner.telemetry.waiting), u64::from(lanes));
    release.send(()).unwrap();
    drive(&mut inner, |inner| disk(inner).idle());
    let want: Vec<_> = prompts
        .iter()
        .map(|tokens| keys_of(&inner, tokens, ColdGroup::DFlash2State, 2)[1])
        .collect();
    assert_eq!(disk(&inner).landed_states, want);
    assert_eq!(disk(&inner).encoded, lanes as usize);
    // The stalling write's own record lies beside them.
    assert_eq!(files(&root, "dflash2_state").len(), lanes as usize + 1);
    let span = memory::encoded_state_bytes_for(
        &inner.decoder.config,
        inner.decoder.prefill_slice_size(),
        inner.has_mtp,
    );
    assert_eq!(disk(&inner).spans(), &[span]);
    let fingerprint = disk(&inner).tier().state_fingerprint;
    for key in want {
        let (layout, label) = store(&inner).state_label(key, fingerprint).unwrap();
        assert_eq!(layout.spans, vec![span]);
        assert_eq!(label.tokens.len(), 64);
    }
}

/// A state counts as durable only with its whole chain, and a state on disk
/// without it is never read: with the copies held back the state lands
/// first; a copy of the directory then (what a crash leaves) restores
/// nothing and its follow-up is a cold one; released, the chain lands and
/// the state is durable.
/// Mutation: a state is durable at its landing → red.
#[test]
fn a_state_is_durable_only_with_its_chain() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    disk_mut(&mut inner).delay = Duration::ZERO;
    disk(&inner).hold(true);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    drive(&mut inner, |inner| !disk(inner).landed_states.is_empty());
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    assert_eq!(count(&inner.telemetry.durable), 0);
    let crash = Root::new();
    copy_namespace(&root, &crash);
    let b = fork(&a, 98, 110, 2);
    {
        let mut after = on_disk(reuse_inner(), &crash);
        let (cached, logits) = turn(&mut after, 1, &b);
        assert_eq!(cached, 0);
        assert_eq!(count(&after.telemetry.disk_restored), 0);
        assert_eq!(logits, cold_logits_on(reuse_inner(), &b));
    }
    disk(&inner).hold(false);
    drive(&mut inner, |inner| count(&inner.telemetry.durable) == 1);
}

/// A written state keeps its copy while its chain can still land: with the
/// copies held in the queue far past the give-up time, the state stays. A
/// chain that can no longer land drops its state: with the queued copies
/// gone the state goes after the give-up time, and nothing stays owed.
/// Mutation: the give-up clock ignores the queued copies → red.
/// Mutation: an owed chain is never given up → red.
#[test]
fn a_state_keeps_its_copy_while_its_chain_is_queued_and_drops_it_once_it_cannot_land() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    disk_mut(&mut inner).delay = Duration::ZERO;
    disk_mut(&mut inner).give_up = Duration::from_millis(50);
    disk(&inner).hold(true);
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    drive(&mut inner, |inner| !disk(inner).landed_states.is_empty());
    std::thread::sleep(Duration::from_millis(200));
    inner.step_disk_now();
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    assert_eq!(count(&inner.telemetry.refused), 0);
    assert!(entry_at(&inner, 96).disk().is_some());
    disk(&inner).discard_queue();
    std::thread::sleep(Duration::from_millis(100));
    drive(&mut inner, |inner| disk(inner).owed_states() == 0);
    assert!(files(&root, "dflash2_state").is_empty());
    assert!(entry_at(&inner, 96).disk().is_none());
    assert_eq!(count(&inner.telemetry.refused), 1);
    assert!(!disk(&inner).plan_owing());
}

/// A persistent tier writes a state its delay after publication while its
/// turn still runs; a temporary one only once the turn ended, under memory
/// demand.
/// Mutation: a point in use waits on a persistent tier too → red.
#[test]
fn a_point_is_copied_while_its_turn_runs() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    disk_mut(&mut inner).delay = Duration::ZERO;
    turn(&mut inner, 1, &prompt(100, 1));
    drive(&mut inner, |_| files(&root, "dflash2_state").len() == 1);

    let root = Root::new();
    let mut inner = reuse_inner();
    open_tier_once(&mut inner, &root.switch_off(), Some("fixture"), (8, 0));
    disk_mut(&mut inner).delay = Duration::ZERO;
    inner.prefix_states.counters.dropped_memory += 1;
    turn(&mut inner, 1, &prompt(100, 1));
    for _ in 0..5 {
        inner.step_disk_now();
    }
    assert!(root.temp_objects(".dflash2_state.safetensors").is_empty());
    assert_eq!(disk(&inner).encoded, 0);
    finish(&mut inner);
    drive(&mut inner, |_| {
        root.temp_objects(".dflash2_state.safetensors").len() == 1
    });
}

/// A conversation that goes on writes only its newest state: the one it
/// went on from is not written, on one sequence and across two.
/// Mutation: a waiting state's conversation is not asked → red (two state
/// objects).
#[test]
fn a_conversation_that_went_on_writes_one_state() {
    let _host = memory::scoped_fixture_host();
    for next in [1, 2] {
        let root = Root::new();
        let mut inner = on_disk(reuse_inner(), &root);
        let a = prompt(70, 1);
        turn(&mut inner, 1, &a);
        finish(&mut inner);
        let b = fork(&a, 68, 100, 3);
        assert_eq!(turn(&mut inner, next, &b).0, 64, "seq {next}");
        finish(&mut inner);
        settle(&mut inner);
        let states = keys_of(&inner, &b, ColdGroup::DFlash2State, 3);
        assert_eq!(files(&root, "dflash2_state").len(), 1, "seq {next}");
        assert!(store(&inner).contains_in(&states[2], ColdGroup::DFlash2State));
        assert_eq!(count(&inner.telemetry.unneeded), 1, "seq {next}");
        assert_eq!(count(&inner.telemetry.durable), 1, "seq {next}");
    }
}

/// `closeCache` writes the waiting states through the model thread, the
/// newest first, and returns by its deadline: two states with their delay
/// ahead are on disk after it, and the closed tier takes nothing more. With
/// a model thread that never answers, the close still returns by its
/// deadline with the turn's blocks on disk, and reports false: its waiting
/// state was not written.
/// Mutation: the model thread's pass ignores a close → red (no state on
/// disk). Mutation: the close ignores the model thread's flush and the
/// parker's hand-over → red (true with the state unwritten).
#[test]
fn close_cache_writes_waiting_points_newest_first() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    assert_eq!(disk(&inner).delay, prefix_disk::DELAY);
    let prompts = [prompt(100, 1), prompt(100, 2)];
    for (seq, tokens) in [1, 2].into_iter().zip(&prompts) {
        turn(&mut inner, seq, tokens);
        finish(&mut inner);
    }
    assert_eq!(count(&inner.telemetry.waiting), 2);
    let (woke, wakes) = std::sync::mpsc::channel::<()>();
    let closer = disk(&inner).closer().upgrade().unwrap();
    closer.set_wake(Arc::new(move || {
        let _ = woke.send(());
    }));
    let closing = std::thread::spawn(move || closer.close(Instant::now() + Duration::from_secs(5)));
    while !closing.is_finished() {
        if wakes.recv_timeout(Duration::from_millis(20)).is_ok() {
            tick(&mut inner);
        }
    }
    assert!(closing.join().unwrap());
    let want: Vec<_> = prompts
        .iter()
        .rev()
        .map(|tokens| keys_of(&inner, tokens, ColdGroup::DFlash2State, 3)[2])
        .collect();
    assert_eq!(disk(&inner).landed_states, want);
    assert_eq!(files(&root, "dflash2_state").len(), 2);
    assert_eq!(count(&inner.telemetry.disk_enabled), 0);
    let (encoded, written, total_bytes) = (
        disk(&inner).encoded,
        objects(&root),
        store(&inner).total_bytes(),
    );
    turn(&mut inner, 3, &prompt(100, 3));
    finish(&mut inner);
    inner.step_disk_now();
    assert_eq!(disk(&inner).encoded, encoded);
    assert_eq!(count(&inner.telemetry.owed), 0);
    assert_eq!(objects(&root), written);
    assert_eq!(store(&inner).total_bytes(), total_bytes);

    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    let closer = disk(&inner).closer().upgrade().unwrap();
    closer.set_wake(Arc::new(|| {}));
    let started = Instant::now();
    let reported = closer.close(started + Duration::from_millis(200));
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "{:?}",
        started.elapsed()
    );
    assert!(files(&root, "dflash2_state").is_empty());
    assert!(
        !reported,
        "closeCache reported true with its waiting state unwritten"
    );
    let namespace = root.namespace();
    let entries = ColdSourceReader::open(&namespace)
        .unwrap()
        .entries()
        .unwrap();
    for key in keys_of(&inner, &a, ColdGroup::Kv, 3) {
        assert!(
            entries
                .iter()
                .any(|entry| entry.key == key && entry.group == ColdGroup::Kv),
            "expected KV block {} in namespace {}",
            key.to_hex(),
            namespace.display()
        );
    }
}

/// A write the tier refuses leaves no disk copy: the staging buffer comes
/// back, the RAM state still serves, and a flush and a dispose do not wait
/// for it. Every write fails: the store keeps a reserve no disk has.
/// Mutation: a failed write keeps its disk copy → red.
#[test]
fn a_refused_write_leaves_no_disk_copy() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (8, 1 << 62));
    disk_mut(&mut inner).delay = Duration::ZERO;
    let manager = store(&inner);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    drive(&mut inner, |inner| disk(inner).idle());
    assert!(entry_at(&inner, 96).disk().is_none());
    assert_eq!(count(&inner.telemetry.refused), 1);
    assert_eq!(count(&inner.telemetry.durable), 0);
    assert!(manager.stats().write_errors > 0);
    let (cached, _) = turn(&mut inner, 3, &fork(&a, 98, 110, 2));
    assert_eq!(cached, 96);
    finish(&mut inner);
    turn(&mut inner, 2, &prompt(100, 2));
    finish(&mut inner);
    drive(&mut inner, |inner| disk(inner).idle());
    assert_eq!(disk(&inner).encoded, 2);
    for round in ["first", "second"] {
        let started = Instant::now();
        inner.flush_disk(started + Duration::from_secs(4));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{round} flush: {:?}",
            started.elapsed()
        );
    }
    let started = Instant::now();
    inner.disk = None;
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(objects(&root), 0);
}

/// The disk's pass copies blocks out at most once per interval, from the
/// decode steps and the drive passes alike: a copy waits for the GPU.
/// Mutation: every call runs the pass → red.
#[test]
fn decode_steps_copy_out_at_most_once_per_interval() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    for _ in 0..3 {
        inner.top_up_disk();
        tick(&mut inner);
    }
    assert_eq!(disk(&inner).step_runs, 1);
    std::thread::sleep(Duration::from_millis(300));
    tick(&mut inner);
    assert_eq!(disk(&inner).step_runs, 2);
}

/// An idle model is woken for its disk work: a state due later and the
/// chain held back under it are written and made durable with no request,
/// the model thread making one pass per wake.
/// Mutation: the parker never wakes the model for a due point → red.
#[test]
fn an_idle_model_is_woken_for_a_due_point() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    disk_mut(&mut inner).delay = Duration::from_millis(200);
    let (woke, wakes) = std::sync::mpsc::channel::<()>();
    disk(&inner)
        .closer()
        .upgrade()
        .unwrap()
        .set_wake(Arc::new(move || {
            let _ = woke.send(());
        }));
    disk(&inner).hold(true);
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    assert!(files(&root, "dflash2_state").is_empty());
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut held = true;
    while files(&root, "dflash2_state").len() != 1 || count(&inner.telemetry.durable) != 1 {
        assert!(Instant::now() < deadline, "the model was never woken");
        if wakes.recv_timeout(Duration::from_millis(50)).is_ok() {
            if held {
                disk(&inner).hold(false);
                held = false;
            }
            tick(&mut inner);
        }
    }
}

/// A dispose gives the waiting states its 2 s on the model thread and never
/// waits for anything else: a state with its whole delay ahead is on disk
/// after the model is dropped and restores; with nothing waiting the drop is
/// quick.
/// Mutation: the model's drop does not write the waiting states → red.
#[test]
fn a_dispose_writes_a_waiting_point() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let a = prompt(100, 1);
    let mut inner = on_disk(reuse_inner(), &root);
    disk(&inner)
        .closer()
        .upgrade()
        .unwrap()
        .set_wake(Arc::new(|| {}));
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    assert_eq!(count(&inner.telemetry.waiting), 1);
    let started = Instant::now();
    drop(inner);
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    let mut inner = on_disk(reuse_inner(), &root);
    disk(&inner)
        .closer()
        .upgrade()
        .unwrap()
        .set_wake(Arc::new(|| {}));
    assert_eq!(turn(&mut inner, 1, &fork(&a, 98, 110, 2)).0, 96);
    finish(&mut inner);
    assert_eq!(count(&inner.telemetry.waiting), 0);
    let started = Instant::now();
    drop(inner);
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "{:?}",
        started.elapsed()
    );
}

/// Memory takes a RAM copy and keeps its disk state: with room for one
/// state, a second conversation's publication takes the first one's RAM
/// copy, whose whole chain is on disk; its entry stays on disk only and
/// memory counts no drop. A follow-up of the first conversation reads it
/// back as a cold model computes it. With only states on disk only left,
/// none of them makes room.
/// Mutation: memory removes a state whose chain is on disk → red.
#[test]
fn memory_takes_the_ram_copy_and_keeps_the_disk_state() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    settle(&mut inner);
    let first = entry_at(&inner, 96).id();
    assert!(prefix_state::durable(entry_at(&inner, 96)));
    let others: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .map(|entry| entry.id())
        .filter(|&id| id != first)
        .collect();
    for id in others {
        inner.prefix_states.store.remove(id);
    }
    let held = inner.prefix_states.bytes();
    let need = memory::state_bytes(&inner.decoder.config, 32, GRID as u64, inner.has_mtp)
        + mlx_core::disk_tier::store::lineage_bytes(32, 1);
    inner.prefix_states.room_override = Some(held + need - 1);
    turn(&mut inner, 2, &prompt(40, 2));
    finish(&mut inner);
    let kept = inner
        .prefix_states
        .store
        .get(first)
        .expect("the state stays");
    assert!(kept.ram().is_none());
    assert!(prefix_state::durable(kept));
    assert_eq!(inner.prefix_states.counters.dropped_memory, 0);
    inner.prefix_states.room_override = None;
    let b = fork(&a, 98, 110, 2);
    let (cached, logits) = turn(&mut inner, 3, &b);
    assert_eq!(cached, 96);
    assert_eq!(count(&inner.telemetry.disk_restored), 1);
    assert_eq!(logits, cold_logits_on(reuse_inner(), &b));
    finish(&mut inner);
    inner.prefix_states.reset(true);
    let left = inner.prefix_states.store.bytes().entries;
    assert!(left > 0);
    assert!(
        inner
            .prefix_states
            .store
            .entries()
            .all(|entry| entry.ram().is_none())
    );
    assert!(inner.prefix_states.room_for(0, 1).is_none());
    assert_eq!(inner.prefix_states.store.bytes().entries, left);
}

/// An idle session demotes its non-media text states to the SSD tier and
/// frees their hot KV blocks: the durable replay state loses only its RAM
/// copy, a disposable checkpoint covered by it is retired, and a later
/// request restores the replay state and its KV chain from disk.
/// Mutation: idle demotion drops RAM without evicting the pool chain, or
/// restores through a RAM state → red.
#[test]
fn idle_demotion_moves_inactive_prefix_ram_to_ssd_and_restores() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    // Release the live request so the published KV chain is cache-only, as
    // it is after the last turn of an idle session.
    inner.finalize_paged_turn(false, 0);
    inner.save_paged_history(&[], &[], false, true).unwrap();
    settle(&mut inner);
    let replay = entry_at(&inner, 96).id();
    assert!(entry_at(&inner, 96).ram().is_some());
    assert!(prefix_state::durable(entry_at(&inner, 96)));
    let chain = entry_at(&inner, 96).chain().to_vec();
    let before = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap();
    assert!(before.allocated_blocks > 0);
    assert_eq!(
        before.allocated_blocks, before.reclaimable_blocks,
        "the released turn's blocks are all cache-only"
    );

    inner.prefix_states.idle_demote_delay_override = Some(Duration::ZERO);
    inner.set_turn_cancel_flag(None);
    tick(&mut inner);

    let kept = inner
        .prefix_states
        .store
        .get(replay)
        .expect("the state stays");
    assert!(kept.ram().is_none());
    assert!(prefix_state::durable(kept));
    assert!(disk(&inner).entry_ssd_intact(kept));
    assert!(
        inner
            .prefix_states
            .store
            .entries()
            .all(|entry| entry.depth() != 64),
        "the disposable checkpoint covered by the replay state is retired"
    );
    let after = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap();
    assert!(after.allocated_blocks < before.allocated_blocks);
    assert!(after.reclaimable_blocks < before.reclaimable_blocks);
    assert_eq!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .prefix_cached_len(&chain),
        0,
        "the demoted state's hot KV chain is gone"
    );
    assert!(inner.prefix_states.counters.ram_dropped >= 2);
    assert!(inner.prefix_states.counters.retired >= 1);

    let b = fork(&a, 98, 110, 2);
    let (cached, logits) = turn(&mut inner, 2, &b);
    assert_eq!(cached, 96);
    assert_eq!(count(&inner.telemetry.disk_restored), 1);
    assert_eq!(logits, cold_logits_on(reuse_inner(), &b));
    finish(&mut inner);
}

/// An open turn suppresses the idle window, and pending SSD writes keep the
/// state RAM-resident until its whole chain is durable.
#[test]
fn idle_demotion_waits_for_an_open_turn_and_durability() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    inner.finalize_paged_turn(false, 0);
    inner.save_paged_history(&[], &[], false, true).unwrap();
    inner.prefix_states.idle_demote_delay_override = Some(Duration::ZERO);

    inner.open_turns.insert(99);
    inner.set_turn_cancel_flag(None);
    tick(&mut inner);
    assert!(entry_at(&inner, 96).ram().is_some());
    inner.open_turns.remove(&99);

    // The state/chain is still owed to the tier: no RAM release yet.
    inner.set_turn_cancel_flag(None);
    tick(&mut inner);
    assert!(entry_at(&inner, 96).ram().is_some());

    settle(&mut inner);
    tick(&mut inner);
    assert!(entry_at(&inner, 96).ram().is_none());
    assert!(prefix_state::durable(entry_at(&inner, 96)));
}

/// Idle demotion also gives the freed KV extents back to the host: the pool
/// shrinks from its grown size down to its configured runway.
/// Mutation: evict prefix-cache blocks without releasing pool extents → red.
#[test]
fn idle_demotion_shrinks_the_pool_toward_its_runway() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    inner.finalize_paged_turn(false, 0);
    inner.save_paged_history(&[], &[], false, true).unwrap();
    settle(&mut inner);
    let adapter = inner.decoder.paged.as_mut().unwrap();
    let before = adapter.block_telemetry().unwrap().total_blocks;
    assert!(before > 16, "fixture pool must have room to shrink");
    adapter.set_extent_growth(4);
    adapter.set_extent_runway_blocks(8);

    inner.prefix_states.idle_demote_delay_override = Some(Duration::ZERO);
    inner.set_turn_cancel_flag(None);
    tick(&mut inner);

    let after = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap()
        .total_blocks;
    assert!(after < before, "the pool shrank {before} -> {after}");
    assert!(after <= 12, "the pool reached its runway: {after}");
    assert!(entry_at(&inner, 96).ram().is_none());

    let b = fork(&a, 98, 110, 2);
    let (cached, logits) = turn(&mut inner, 2, &b);
    assert_eq!(cached, 96);
    assert_eq!(logits, cold_logits_on(reuse_inner(), &b));
    finish(&mut inner);
}

/// A state published again at the block of a state on disk only takes its
/// RAM copy back there: one entry at the block, both copies, nothing
/// waiting and nothing encoded again.
/// Mutation: the publication stores the cell as a new state → red (the
/// entry keeps no RAM copy).
#[test]
fn a_republished_state_takes_its_ram_copy_back() {
    use mlx_core::engine::backend::ResetScope;
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    settle(&mut inner);
    assert!(prefix_state::durable(entry_at(&inner, 96)));
    let encoded = disk(&inner).encoded;
    inner.reset_caches(ResetScope::Command).unwrap();
    assert!(entry_at(&inner, 96).ram().is_none());
    assert_eq!(turn(&mut inner, 1, &a).0, 0);
    finish(&mut inner);
    let at_block: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .filter(|entry| entry.depth() == 96)
        .collect();
    assert_eq!(at_block.len(), 1);
    assert!(at_block[0].ram().is_some());
    assert!(prefix_state::durable(at_block[0]));
    assert_eq!(count(&inner.telemetry.waiting), 0);
    assert_eq!(disk(&inner).encoded, encoded);
}

/// A restarted persistent load takes back, before any turn, each state
/// whose whole chain is on the tier, as a state on disk only: of two
/// conversations written, the one that lost a KV block stays out.
/// Mutation: the open takes nothing back → red.
#[test]
fn a_restart_adopts_states_with_whole_chains() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let (a, b) = (prompt(100, 1), prompt(100, 2));
    {
        let mut inner = on_disk(reuse_inner(), &root);
        for (seq, tokens) in [(1, &a), (2, &b)] {
            turn(&mut inner, seq, tokens);
            finish(&mut inner);
        }
        settle(&mut inner);
        assert_eq!(files(&root, "dflash2_state").len(), 2);
        let lost = keys_of(&inner, &b, ColdGroup::Kv, 3)[1];
        assert!(store(&inner).remove(&lost));
    }
    let inner = on_disk(reuse_inner(), &root);
    assert_eq!(count(&inner.telemetry.adopted), 1);
    let entries: Vec<_> = inner.prefix_states.store.entries().collect();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].tokens(), &a[..96]);
    assert!(entries[0].ram().is_none());
    assert!(prefix_state::durable(entries[0]));
    assert_eq!(count(&inner.telemetry.states), 0);
}

/// On a load with the MTP head a state without one of its draft segments
/// is not taken back, and its follow-up prefills as a cold one.
/// Mutation: the adoption skips the segment check → red.
#[test]
fn a_state_without_its_draft_segments_is_not_adopted() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let a = first_conversation(&root, &reuse_inner);
    let segments = files(&root, "hybrid_draft");
    assert_eq!(segments.len(), 2);
    std::fs::remove_file(&segments[0]).unwrap();
    let mut inner = on_disk(reuse_inner(), &root);
    assert!(inner.has_mtp);
    assert_eq!(count(&inner.telemetry.adopted), 0);
    let b = fork(&a, 98, 110, 2);
    let (cached, logits) = turn(&mut inner, 1, &b);
    assert_eq!(cached, 0);
    assert_eq!(logits, cold_logits_on(reuse_inner(), &b));
}

/// A crash between a write and its landing leaves nothing that is read: a
/// writer's temporary file beside a whole state goes at the reopen and the
/// state comes back; a state file cut short is not taken back and goes; a
/// whole state whose last KV block never landed is not taken back. Each
/// follow-up gives a cold model's logits.
/// Mutation: the adoption skips the chain check → red (the third case
/// takes the state back).
#[test]
fn a_half_written_state_is_never_read() {
    let _host = memory::scoped_fixture_host();
    let template = Root::new();
    let a = first_conversation(&template, &reuse_inner);
    let fixture = reuse_inner();
    let state = keys_of(&fixture, &a, ColdGroup::DFlash2State, 3)[2];
    let kv = keys_of(&fixture, &a, ColdGroup::Kv, 3);
    let b = fork(&a, 98, 110, 2);
    let want_logits = cold_logits_on(reuse_inner(), &b);
    for case in ["writer temp", "cut short", "last block"] {
        let root = Root::new();
        copy_namespace(&template, &root);
        let namespace = root.namespace();
        let state_file = files(&root, "dflash2_state").remove(0);
        let bytes = std::fs::read(&state_file).unwrap();
        let temp = namespace.join(format!(".{}.{}.{}.tmp", state.to_hex(), 4242, 7));
        let want = match case {
            "writer temp" => {
                std::fs::write(&temp, &bytes[..bytes.len() / 2]).unwrap();
                1
            }
            "cut short" => {
                std::fs::write(&state_file, &bytes[..bytes.len() / 2]).unwrap();
                0
            }
            _ => {
                let mgr = ColdCacheManager::open_at_with_mode(
                    namespace.clone(),
                    1 << 30,
                    0,
                    8,
                    ColdStorageMode::from_env_default(),
                )
                .unwrap();
                assert!(mgr.remove(&kv[2]));
                assert!(mgr.close(Duration::from_secs(10)));
                0
            }
        };
        let mut inner = on_disk(reuse_inner(), &root);
        assert_eq!(count(&inner.telemetry.adopted), want, "{case}");
        assert!(!temp.exists(), "{case}");
        if case == "cut short" {
            assert!(!state_file.exists(), "{case}");
        }
        let (cached, logits) = turn(&mut inner, 1, &b);
        assert_eq!(cached, if want == 1 { 96 } else { 0 }, "{case}");
        assert_eq!(logits, want_logits, "{case}");
    }
}

/// Only a persistent tier with an empty store takes states back: a
/// temporary tier holding a whole state takes back none, and neither does a
/// persistent one whose store holds one.
/// Mutation: the guard does not ask whether the tier is persistent → red.
#[test]
fn a_temporary_tier_adopts_nothing() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = reuse_inner();
    open_tier_once(&mut inner, &root.switch_off(), Some("fixture"), (8, 0));
    assert!(!disk(&inner).tier().persistent);
    disk_mut(&mut inner).delay = Duration::ZERO;
    inner.prefix_states.counters.dropped_memory += 1;
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    drive(&mut inner, |inner| {
        inner
            .prefix_states
            .store
            .entries()
            .any(prefix_state::durable)
    });
    inner.prefix_states.reset(false);
    let config = inner.decoder.config.clone();
    let disk = inner.disk.as_mut().unwrap();
    assert_eq!(disk.adopt(&mut inner.prefix_states.store, &config), 0);

    let root = Root::new();
    first_conversation(&root, &reuse_inner);
    let mut inner = on_disk(reuse_inner(), &root);
    assert_eq!(inner.prefix_states.store.bytes().entries, 1);
    let config = inner.decoder.config.clone();
    let disk = inner.disk.as_mut().unwrap();
    assert_eq!(disk.adopt(&mut inner.prefix_states.store, &config), 0);
    assert_eq!(inner.prefix_states.store.bytes().entries, 1);
}

/// The napi object's handle names the namespace directory its persistent
/// tier opened, read from the tier; after the close, and for a temporary
/// tier, it names none.
/// Mutation: the tier names its namespace after its close → red.
#[test]
fn the_tier_handle_names_the_open_namespace() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let inner = on_disk(reuse_inner(), &root);
    let handle = disk(&inner).tier_handle();
    let dir = root.namespace();
    assert_eq!(dir, disk(&inner).tier().dir());
    assert_eq!(
        handle.namespace().as_deref(),
        dir.file_name().and_then(|name| name.to_str())
    );
    let closer = disk(&inner).closer().upgrade().unwrap();
    assert!(closer.close(Instant::now() + Duration::from_secs(5)));
    assert_eq!(handle.namespace(), None);
    let mut temporary = reuse_inner();
    open_tier_once(&mut temporary, &root.switch_off(), Some("fixture"), (8, 0));
    assert!(!disk(&temporary).tier().persistent);
    assert_eq!(disk(&temporary).tier_handle().namespace(), None);
}

/// `tokens`' turn on sequence 1 written with its state landing before its
/// chain, so the state is the conversation's oldest object; its entry and
/// state key.
fn written_state_first(
    inner: &mut Inner,
    tokens: &[u32],
) -> (
    mlx_core::disk_tier::store::EntryId,
    mlx_paged_attn::ColdCacheKey,
) {
    disk_mut(inner).delay = Duration::ZERO;
    disk(inner).hold(true);
    turn(inner, 1, tokens);
    finish(inner);
    drive(inner, |inner| !disk(inner).landed_states.is_empty());
    disk(inner).hold(false);
    drive(inner, |inner| count(&inner.telemetry.durable) == 1);
    let entry = entry_at(inner, 96);
    (entry.id(), entry.disk().unwrap().key)
}

/// A state object the tier's quota takes leaves the store: the next
/// conversation's writes take the first one's state, its oldest object; an
/// entry with its RAM copy loses its disk copy, one on disk only goes and
/// its follow-up reads nothing from disk and gives a cold model's logits.
/// Mutation: the pass does not read the quota's evictions → red.
#[test]
fn an_evicted_state_leaves_the_store() {
    let _host = memory::scoped_fixture_host();
    let a = prompt(100, 1);
    let (unit, block) = {
        let root = Root::new();
        let mut inner = on_disk(reuse_inner(), &root);
        written_state_first(&mut inner, &a);
        let kv = keys_of(&inner, &a, ColdGroup::Kv, 1)[0];
        let block = ColdSourceReader::open(&root.namespace())
            .unwrap()
            .entries()
            .unwrap()
            .into_iter()
            .find(|entry| entry.key == kv && entry.group == ColdGroup::Kv)
            .unwrap()
            .bytes;
        (store(&inner).total_bytes(), block)
    };
    for disk_only in [false, true] {
        let root = Root::new();
        let options = root.options_of(unit + block / 2);
        let mut inner = on_disk_under(reuse_inner(), &options, "fixture", (8, 0));
        let (first, key) = written_state_first(&mut inner, &a);
        let manager = store(&inner);
        assert!(manager.contains_in(&key, ColdGroup::DFlash2State));
        if disk_only {
            inner.prefix_states.release(first);
            assert!(
                inner
                    .prefix_states
                    .store
                    .get(first)
                    .unwrap()
                    .ram()
                    .is_none()
            );
        }
        turn(&mut inner, 2, &prompt(100, 2));
        finish(&mut inner);
        drive(&mut inner, |inner| {
            !manager.contains_in(&key, ColdGroup::DFlash2State)
                && inner
                    .prefix_states
                    .store
                    .get(first)
                    .is_none_or(|entry| entry.disk().is_none())
        });
        let case = format!("disk only {disk_only}");
        match inner.prefix_states.store.get(first) {
            Some(entry) => {
                assert!(!disk_only, "{case}: the entry stays");
                assert!(entry.ram().is_some(), "{case}");
            }
            None => assert!(disk_only, "{case}: the entry goes"),
        }
        if disk_only {
            let b = fork(&a, 98, 110, 3);
            let (cached, logits) = turn(&mut inner, 3, &b);
            assert!(cached < 96, "{case}: {cached}");
            assert_eq!(count(&inner.telemetry.disk_restored), 0, "{case}");
            assert_eq!(logits, cold_logits_on(reuse_inner(), &b), "{case}");
        }
    }
}

/// Media cells round-trip their exact `is_media`, `rope_delta`,
/// `media_prompt_len`, `media_digests`, and layer arrays through `FORMAT = 5`
/// on both `has_mtp = true` and `has_mtp = false` lanes, and malformed headers
/// (excess digest count, non-media with media fields, media with draft) are
/// rejected cleanly without unbounded allocation.
#[test]
fn media_cell_format_v4_round_trip_and_header_validation() {
    let _host = memory::scoped_fixture_host();
    let mut inner = reuse_inner();
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    let text_cell = inner
        .prefix_states
        .store
        .entries()
        .find(|entry| entry.depth() == 96)
        .and_then(|entry| entry.ram())
        .unwrap();
    let digests = vec![
        [
            0x1111_2222_3333_4444,
            0x5555_6666_7777_8888,
            0x9999_AAAA_BBBB_CCCC,
            0xDDDD_EEEE_FFFF_0001,
        ],
        [
            0x0102_0304_0506_0708,
            0x090A_0B0C_0D0E_0F10,
            0x1112_1314_1516_1718,
            0x191A_1B1C_1D1E_1F20,
        ],
    ];
    let media_cell = prefix_state::Cell {
        grid: text_cell.grid,
        layers: clone_layers(text_cell),
        draft: None,
        is_media: true,
        rope_delta: -42,
        media_digests: digests.clone(),
        media_prompt_len: 80,
        media_splits_image: false,
    };
    let layers = media_cell.layers.len();
    for lane_has_mtp in [false, true] {
        let span = memory::encoded_state_bytes(&inner.decoder.config, lane_has_mtp) as usize;
        assert!(prefix_disk::encoded_len(&media_cell) <= span);
        let mut buf = vec![0u8; span];
        assert!(prefix_disk::encode_cell_into(&media_cell, &mut buf).unwrap());
        let got = prefix_disk::decode_cell(&buf, layers, lane_has_mtp, Vec::new()).unwrap();
        assert!(got.is_media());
        assert!(got.is_media);
        assert!(got.draft.is_none());
        assert_eq!(got.rope_delta, -42);
        assert_eq!(got.media_digests, digests);
        assert_eq!(got.media_prompt_len, 80);
        assert!(record_bits(&got) == record_bits(&media_cell));

        // Corrupt `digests_len` past MAX_MEDIA_DIGESTS (64) -> rejected.
        let mut too_many = buf.clone();
        too_many[38..42].copy_from_slice(&65u32.to_le_bytes());
        assert!(prefix_disk::decode_cell(&too_many, layers, lane_has_mtp, Vec::new()).is_none());

        // Corrupt `is_media = 0` while `rope_delta != 0` -> rejected.
        let mut non_media_with_delta = buf.clone();
        non_media_with_delta[21] = 0;
        assert!(
            prefix_disk::decode_cell(&non_media_with_delta, layers, lane_has_mtp, Vec::new())
                .is_none()
        );

        // Corrupt `draft = 1` while `is_media = 1` -> rejected.
        let mut media_with_draft = buf.clone();
        media_with_draft[20] = 1;
        assert!(
            prefix_disk::decode_cell(&media_with_draft, layers, lane_has_mtp, Vec::new()).is_none()
        );
    }

    // Media cell with a draft payload must refuse to encode.
    let bad_media = prefix_state::Cell {
        grid: text_cell.grid,
        layers: clone_layers(text_cell),
        draft: text_cell.draft.clone(),
        is_media: true,
        rope_delta: -42,
        media_digests: digests,
        media_prompt_len: 80,
        media_splits_image: false,
    };
    let span = memory::encoded_state_bytes(&inner.decoder.config, true) as usize;
    let mut buf = vec![0u8; span];
    assert!(!prefix_disk::encode_cell_into(&bad_media, &mut buf).unwrap());
}

/// 64 distinct image digests fit inside the v5 `STATE_HEADER_BYTES` span on
/// both `lane_has_mtp = false` and `lane_has_mtp = true` lanes and round-trip
/// bit-for-bit, whereas 65 digests are refused by both `encode_cell_into` and
/// `PrefixCodec::state_matches_lane`.
#[test]
fn media_cell_64_digests_round_trip_and_65_refused() {
    use mlx_core::disk_tier::prefix_disk::PrefixCodec;

    let _host = memory::scoped_fixture_host();
    let mut inner = reuse_inner();
    turn(&mut inner, 1, &prompt(100, 1));
    finish(&mut inner);
    let text_cell = inner
        .prefix_states
        .store
        .entries()
        .find(|entry| entry.depth() == 96)
        .and_then(|entry| entry.ram())
        .unwrap();
    let clone_layers = || {
        text_cell
            .layers
            .iter()
            .map(|layer| prefix_state::LayerCell {
                conv: layer.conv.clone(),
                recurrent: layer.recurrent.clone(),
                ple_conv: layer.ple_conv.clone(),
                index_blocks: layer.index_blocks,
            })
            .collect::<Vec<_>>()
    };
    let make_digests = |count: usize| -> Vec<media::MediaDigest> {
        (0..count as u64)
            .map(|i| {
                [
                    0x1000_0000_0000_0001u64.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    0x2000_0000_0000_0002u64.wrapping_add(i.wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                    0x3000_0000_0000_0003u64.wrapping_add(i.wrapping_mul(0x94D0_49BB_1331_11EB)),
                    0x4000_0000_0000_0004u64.wrapping_add(i),
                ]
            })
            .collect()
    };

    let digests_64 = make_digests(64);
    let cell_64 = prefix_state::Cell {
        grid: text_cell.grid,
        layers: clone_layers(),
        draft: None,
        is_media: true,
        rope_delta: -1024,
        media_digests: digests_64.clone(),
        media_prompt_len: 4128,
        media_splits_image: false,
    };
    let cell_65 = prefix_state::Cell {
        grid: text_cell.grid,
        layers: clone_layers(),
        draft: None,
        is_media: true,
        rope_delta: -1024,
        media_digests: make_digests(65),
        media_prompt_len: 4192,
        media_splits_image: false,
    };
    let layers = cell_64.layers.len();

    for lane_has_mtp in [false, true] {
        let span = memory::encoded_state_bytes(&inner.decoder.config, lane_has_mtp) as usize;
        let codec = prefix_disk::Qwen4Codec::from_shape(&prefix_disk::LaneShape {
            span: span as u64,
            layers,
            grid: cell_64.grid,
            has_mtp: lane_has_mtp,
        });
        assert!(
            codec.state_matches_lane(&cell_64, 96),
            "64-digest media cell must match lane (has_mtp={lane_has_mtp})"
        );
        assert!(
            prefix_disk::encoded_len(&cell_64) <= span,
            "64-digest media cell ({} B) must fit inside v5 span ({span} B)",
            prefix_disk::encoded_len(&cell_64)
        );
        let mut buf = vec![0u8; span];
        assert!(prefix_disk::encode_cell_into(&cell_64, &mut buf).unwrap());
        let got = prefix_disk::decode_cell(&buf, layers, lane_has_mtp, Vec::new()).unwrap();
        assert!(got.is_media());
        assert!(got.is_media);
        assert!(got.draft.is_none());
        assert_eq!(got.rope_delta, -1024);
        assert_eq!(got.media_prompt_len, 4128);
        assert_eq!(got.media_digests.len(), 64);
        assert_eq!(got.media_digests, digests_64);
        assert!(record_bits(&got) == record_bits(&cell_64));

        // 65 digests must be refused by both `encode_cell_into` and `state_matches_lane`.
        assert!(
            !codec.state_matches_lane(&cell_65, 96),
            "65-digest media cell must be refused by state_matches_lane (has_mtp={lane_has_mtp})"
        );
        let mut buf_65 = vec![0u8; span];
        assert!(
            !prefix_disk::encode_cell_into(&cell_65, &mut buf_65).unwrap(),
            "65-digest media cell must be refused by encode_cell_into (has_mtp={lane_has_mtp})"
        );
    }
}

/// RAM eviction prefers durable (SSD-backed) entries over non-durable entries
/// (even when the durable entry is more recently used), and among non-durable
/// entries prefers evicting text states before image states.
#[test]
fn durable_text_state_is_evicted_from_ram_before_non_durable_image_state() {
    use mlx_core::disk_tier::store::{Lineage, StateClass, lineage_bytes};
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    settle(&mut inner);

    // Keep only the durable text replay state at depth 96.
    let text_id = entry_at(&inner, 96).id();
    assert!(prefix_state::durable(entry_at(&inner, 96)));
    let others: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .map(|entry| entry.id())
        .filter(|&id| id != text_id)
        .collect();
    for id in others {
        inner.prefix_states.store.remove(id);
    }

    let (grid, media_layers, text2_layers, text2_draft) = {
        let cell = inner
            .prefix_states
            .store
            .get(text_id)
            .and_then(|entry| entry.ram())
            .unwrap();
        (
            cell.grid,
            clone_layers(cell),
            clone_layers(cell),
            cell.draft.clone(),
        )
    };

    // Insert a non-durable image state, then touch the durable text state so
    // the durable text state has a STRICTLY NEWER `last_used` stamp.
    let media_tokens = prompt(96, 7);
    let media_id = inner
        .prefix_states
        .store
        .insert(
            Lineage {
                tokens: &media_tokens,
                extra_keys: &[],
                salt: 0,
            },
            prefix_state::Cell {
                grid,
                layers: media_layers,
                draft: None,
                is_media: true,
                rope_delta: -12,
                media_digests: vec![[1, 2, 3, 4]],
                media_prompt_len: 64,
                media_splits_image: false,
            },
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    inner.prefix_states.store.touch(text_id);
    assert!(
        inner.prefix_states.store.get(text_id).unwrap().last_used()
            > inner.prefix_states.store.get(media_id).unwrap().last_used()
    );

    // Tight room forcing 1 victim: durable text state must be chosen before
    // the older non-durable image state.
    let held = inner.prefix_states.bytes();
    let need = memory::state_bytes(&inner.decoder.config, 32, GRID as u64, inner.has_mtp)
        + lineage_bytes(32, 1);
    let (victims, _) = inner.prefix_states.room_for(held + need - 1, need).unwrap();
    assert_eq!(
        victims,
        vec![text_id],
        "durable SSD-backed text state must be evicted from RAM before non-durable image state"
    );
    inner.prefix_states.release(text_id);
    assert!(
        inner
            .prefix_states
            .store
            .get(text_id)
            .unwrap()
            .ram()
            .is_none()
    );
    assert!(prefix_state::durable(
        inner.prefix_states.store.get(text_id).unwrap()
    ));
    assert!(
        inner
            .prefix_states
            .store
            .get(media_id)
            .unwrap()
            .ram()
            .is_some()
    );
    assert_eq!(inner.prefix_states.counters.dropped_memory, 0);

    // Without disk backing (both non-durable), a newer non-durable text state
    // must still be evicted before the older non-durable image state.
    let text2_tokens = prompt(96, 9);
    let text2_id = inner
        .prefix_states
        .store
        .insert(
            Lineage {
                tokens: &text2_tokens,
                extra_keys: &[],
                salt: 0,
            },
            prefix_state::Cell {
                grid,
                layers: text2_layers,
                draft: text2_draft,
                is_media: false,
                rope_delta: 0,
                media_digests: Vec::new(),
                media_prompt_len: 0,
                media_splits_image: false,
            },
            StateClass::Ordinary,
        )
        .unwrap()
        .id;
    assert!(
        inner.prefix_states.store.get(text2_id).unwrap().last_used()
            > inner.prefix_states.store.get(media_id).unwrap().last_used()
    );
    let held2 = inner.prefix_states.bytes();
    let (victims2, _) = inner
        .prefix_states
        .room_for(held2 + need - 1, need)
        .unwrap();
    assert_eq!(
        victims2,
        vec![text2_id],
        "non-durable text state must be evicted before non-durable image state"
    );
}

/// Finding 5 regression: if one SSD chain object of a previously-durable entry
/// has been evicted from the cold-cache index, RAM eviction must prefer a
/// still-intact durable entry instead of giving durable-first priority to the
/// degraded entry.
#[test]
fn ram_eviction_prefers_intact_ssd_chain_over_degraded_durable_entry() {
    use mlx_core::disk_tier::store::{Lineage, lineage_bytes};
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);

    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    settle(&mut inner);
    let id_a = inner
        .prefix_states
        .store
        .entries()
        .find(|entry| entry.depth() == 96)
        .unwrap()
        .id();

    let b = prompt(100, 2);
    turn(&mut inner, 2, &b);
    finish(&mut inner);
    settle(&mut inner);
    let id_b = inner
        .prefix_states
        .store
        .entries()
        .find(|entry| entry.depth() == 96 && entry.id() != id_a)
        .unwrap()
        .id();

    // Keep only the two settled depth-96 entries so eviction chooses between them.
    let others: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .map(|entry| entry.id())
        .filter(|&id| id != id_a && id != id_b)
        .collect();
    for id in others {
        inner.prefix_states.store.remove(id);
    }

    assert!(prefix_state::durable(
        inner.prefix_states.store.get(id_a).unwrap()
    ));
    assert!(prefix_state::durable(
        inner.prefix_states.store.get(id_b).unwrap()
    ));
    assert!(inner.entry_durable_intact(inner.prefix_states.store.get(id_a).unwrap()));
    assert!(inner.entry_durable_intact(inner.prefix_states.store.get(id_b).unwrap()));
    assert!(
        inner.prefix_states.store.get(id_b).unwrap().last_used()
            > inner.prefix_states.store.get(id_a).unwrap().last_used()
    );

    // Remove one SSD KV block from the OLDER entry `id_a`'s chain: its store
    // `DiskCopy` still reads `landed && !chain_owed`, yet its SSD chain is no
    // longer intact.
    let fp = fixture_fingerprint(&inner, "fixture");
    let kv_key_a = {
        let entry = inner.prefix_states.store.get(id_a).unwrap();
        let lineage = Lineage {
            tokens: entry.tokens(),
            extra_keys: entry.extra_keys(),
            salt: entry.salt(),
        };
        mlx_core::disk_tier::state_disk::lineage_keys(
            ColdGroup::Kv,
            fp,
            lineage,
            prefix_state::BLOCK_ROWS as u32,
        )[0]
    };
    assert!(store(&inner).remove(&kv_key_a));

    assert!(prefix_state::durable(
        inner.prefix_states.store.get(id_a).unwrap()
    ));
    assert!(!inner.entry_durable_intact(inner.prefix_states.store.get(id_a).unwrap()));
    assert!(inner.entry_durable_intact(inner.prefix_states.store.get(id_b).unwrap()));

    // Even though `id_b` is strictly newer than `id_a`, RAM planning must pick
    // `id_b` because `id_b`'s SSD chain is intact while `id_a`'s is degraded.
    let held = inner.prefix_states.bytes();
    let need = memory::state_bytes(&inner.decoder.config, 32, GRID as u64, inner.has_mtp)
        + lineage_bytes(32, 1);
    inner.prefix_states.room_override = Some(held + need - 1);
    let (idle_victims, state_victims, _) = inner.plan_state_room_victims(3, need).unwrap();
    assert!(idle_victims.is_empty());
    assert_eq!(
        state_victims,
        vec![id_b],
        "RAM eviction must prefer still-intact durable entry id_b over degraded entry id_a"
    );
    inner.prefix_states.room_override = None;

    // `reclaim_for_scheduled_state` must apply the same intact-SSD ordering.
    assert!(inner.reclaim_for_scheduled_state(1));
    assert!(inner.prefix_states.store.get(id_b).unwrap().ram().is_none());
    assert!(inner.prefix_states.store.get(id_a).unwrap().ram().is_some());
}

/// Finding 3 regression: inside an exclusive chat barrier, when an optional
/// state capture cannot fit in `state_room` even after evicting EVERY eligible
/// idle peer row, `plan_state_room_victims` returns `None` and evicts ZERO
/// peers; when attainable, it selects only the minimal LRU prefix of peers.
#[test]
fn unattainable_state_room_does_not_evict_any_idle_parked_peer() {
    let _host = memory::scoped_fixture_host();
    let mut inner = reuse_inner();

    // Park 3 distinct idle peers (seqs 1, 2, 3) with LRU order 1 < 2 < 3.
    for seq in 1..=3u32 {
        turn(&mut inner, seq, &prompt(60, seq));
        finish(&mut inner);
    }
    inner.activate_paged_seq(4).unwrap();
    assert_eq!(inner.rows.len(), 3);
    assert!(inner.open_turns.is_empty());
    // Clear stored states so `state_room` depends solely on parked rows.
    let all_ids: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .map(|entry| entry.id())
        .collect();
    for id in all_ids {
        inner.prefix_states.store.remove(id);
    }
    assert_eq!(inner.prefix_states.bytes(), 0);

    inner.in_chat_barrier = true;

    // 1. Unattainable even after evicting ALL 3 idle peers -> returns `None`
    //    and leaves every single parked peer intact.
    let max_attainable = inner.projected_state_room_excluding(&[1, 2, 3]);
    assert!(
        inner
            .plan_state_room_victims(4, max_attainable.saturating_add(1))
            .is_none(),
        "unattainable state capture must refuse without evicting peers"
    );
    assert_eq!(inner.rows.len(), 3);
    assert!(inner.evicted_barrier_seqs.is_empty());
    for seq in 1..=3u32 {
        assert!(inner.rows.contains_key(&seq));
    }

    // 2. Also verify tiny dynamic budget (0 attainable room) evicts zero peers.
    let saved_budget = inner.memory_plan.dynamic_budget_bytes;
    inner.memory_plan.dynamic_budget_bytes = 1;
    assert!(inner.plan_state_room_victims(4, 1).is_none());
    assert_eq!(inner.rows.len(), 3);
    assert!(inner.evicted_barrier_seqs.is_empty());
    inner.memory_plan.dynamic_budget_bytes = saved_budget;

    // 3. Attainable only after evicting 2 LRU peers -> plans minimal `[1, 2]`,
    //    leaving peer 3 untouched and mutating nothing until committed.
    let room_after_1 = inner.projected_state_room_excluding(&[1]);
    let room_after_2 = inner.projected_state_room_excluding(&[1, 2]);
    assert!(room_after_2 > room_after_1);
    let need_two = room_after_1 + 1;
    let (planned_idle, planned_states, _) = inner.plan_state_room_victims(4, need_two).unwrap();
    assert_eq!(planned_idle, vec![1, 2]);
    assert!(planned_states.is_empty());
    assert_eq!(inner.rows.len(), 3);
    assert!(inner.evicted_barrier_seqs.is_empty());
}

/// Structural prefix anchors (`BP1` and `BP2`) in `qwen4_exp`:
/// 1. 4-user Portato-like Turn 1 persists `BP1` (32), `BP2` (64), AND `replay`
///    (96) to SSD even though `replay` supersedes `BP1` and `BP2` in the store,
///    retiring any rolling checkpoint below an interior head.
/// 2. After restart + SSD adopt:
///    - Session 2 (same prefix up to `BP2`, different `<user_query>`) hits `BP2`
///      (64) from SSD with bit-exact cold logits.
///    - Session 3 (different folder in `u0`, diverges after `BP1`) hits `BP1`
///      (32) from SSD with bit-exact cold logits.
/// 3. Turn 1 -> Turn 2 superseding: Turn 1's `replay` (`head=false`) is skipped
///    as `unneeded`, while `BP1` (`head=true`) and Turn 2's `replay` persist to
///    SSD; and when `BP2 == replay` (short query), `BP2` carries `head=true`
///    and persists across Turn 2 so Session 2 hits `BP2` from SSD.
#[test]
fn structural_prefix_anchors_persist_across_restart_and_superseding() {
    const ASST: [u32; 2] = [62, 63];
    const USER: [u32; 2] = [1, 2];

    let _host = memory::scoped_fixture_host();
    let make_anchor_inner = || {
        let mut inner = reuse_inner();
        inner.prefix_states.open = ASST.to_vec();
        inner.prefix_states.user_open = USER.to_vec();
        inner.prefix_states.min_anchor_tokens = GRID;
        inner
    };

    // Build a 4-user Portato Turn 1 within the 128-token fixture window:
    // sys(34) + u0(12) + u1(10) + u2(10) + u3(32) + asst(2) + tail(2) = 102 tokens.
    // u0 at 34 -> BP1 = 32; u3 at 66 -> BP2 = 64; asst at 98 -> replay = 96.
    let sys = prompt(34, 1);
    let u0_a = [&USER[..], &prompt(10, 2)].concat();
    let u0_b = [&USER[..], &prompt(10, 9)].concat();
    let u1 = [&USER[..], &prompt(8, 3)].concat();
    let u2 = [&USER[..], &prompt(8, 4)].concat();
    let u3_a = [&USER[..], &prompt(30, 5)].concat();
    let u3_b = [&USER[..], &prompt(30, 6)].concat();
    let gen_prompt = [&ASST[..], &prompt(2, 7)].concat();

    let t1 = [sys.as_slice(), &u0_a, &u1, &u2, &u3_a, &gen_prompt].concat();
    assert_eq!(t1.len(), 102);

    // 1. Turn 1 persists BP1 (32), BP2 (64), and replay (96) to SSD even though
    //    replay (96) supersedes BP1 and BP2 in `HybridStateStore`.
    let root = Root::new();
    {
        let mut inner = on_disk(make_anchor_inner(), &root);
        let (cached, _) = turn(&mut inner, 1, &t1);
        assert_eq!(cached, 0);
        finish(&mut inner);
        settle(&mut inner);

        assert_eq!(
            files(&root, "dflash2_state").len(),
            3,
            "BP1 (32), BP2 (64), and replay (96) must all persist to SSD"
        );
        assert_eq!(count(&inner.telemetry.unneeded), 0);
        assert_eq!(count(&inner.telemetry.durable), 3);
        assert!(entry_at(&inner, 32).disk().unwrap().landed);
        assert!(entry_at(&inner, 64).disk().unwrap().landed);
        assert!(entry_at(&inner, 96).disk().unwrap().landed);
    }

    // 2. Restart -> Session 2 (same prefix up to BP2, different query u3_b) hits BP2 (64).
    let session2_diff_query = [sys.as_slice(), &u0_a, &u1, &u2, &u3_b, &gen_prompt].concat();
    let cold_s2 = cold_logits_on(make_anchor_inner(), &session2_diff_query);
    {
        let mut restarted = on_disk(make_anchor_inner(), &root);
        assert_eq!(count(&restarted.telemetry.adopted), 3);
        let (cached, logits) = turn(&mut restarted, 1, &session2_diff_query);
        assert_eq!(cached, 64, "Session 2 must hit BP2 (64) from SSD");
        assert_eq!(count(&restarted.telemetry.disk_restored), 1);
        assert_eq!(
            logits, cold_s2,
            "BP2 SSD restore must be bit-exact with cold"
        );
        finish(&mut restarted);
    }

    // 3. Restart -> Session 3 (different folder in u0_b, diverges after BP1) hits BP1 (32).
    let session3_diff_folder = [sys.as_slice(), &u0_b, &u1, &u2, &u3_a, &gen_prompt].concat();
    let cold_s3 = cold_logits_on(make_anchor_inner(), &session3_diff_folder);
    {
        let mut restarted = on_disk(make_anchor_inner(), &root);
        assert_eq!(count(&restarted.telemetry.adopted), 4);
        let (cached, logits) = turn(&mut restarted, 1, &session3_diff_folder);
        assert_eq!(cached, 32, "Session 3 must hit BP1 (32) from SSD");
        assert_eq!(count(&restarted.telemetry.disk_restored), 1);
        assert_eq!(
            logits, cold_s3,
            "BP1 SSD restore must be bit-exact with cold"
        );
        finish(&mut restarted);
    }

    // 4. Rolling checkpoint retirement below an interior head:
    //    sys(66) + u0(32) + asst(2) + tail(2) = 102 -> rolling checkpoint at 32,
    //    interior BP1 at 64 (retires checkpoint 32!), replay at 96.
    {
        let mut inner = make_anchor_inner();
        let long_sys = [
            prompt(66, 11).as_slice(),
            &USER,
            &prompt(30, 12),
            &gen_prompt,
        ]
        .concat();
        assert_eq!(turn(&mut inner, 1, &long_sys).0, 0);
        finish(&mut inner);
        assert_eq!(
            inner.prefix_states.counters.retired, 1,
            "interior BP1 at 64 must retire the rolling checkpoint at 32"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| !e.checkpoint()),
            "no orphaned rolling checkpoint below interior head may remain in RAM"
        );
    }

    // 5. Turn 1 -> Turn 2 superseding: single-user prompt with BP1=32 (head=true)
    //    and replay1=64 (head=false); Turn 2 extends to replay2=96 (head=false).
    //    BP1 and replay2 persist to SSD; replay1 is skipped as unneeded.
    {
        let root2 = Root::new();
        let mut inner = on_disk(make_anchor_inner(), &root2);
        let turn1 = [
            sys.as_slice(),
            &USER,
            &prompt(30, 21),
            &ASST,
            &prompt(2, 22),
        ]
        .concat();
        assert_eq!(turn(&mut inner, 1, &turn1).0, 0);
        finish(&mut inner);

        // Turn 2 extends Turn 1 before settling: asst at 98 -> replay2 = 96.
        let turn2 = [
            &turn1[..turn1.len() - 2],
            &prompt(10, 23),
            &USER,
            &prompt(18, 24),
            &ASST,
            &prompt(2, 25),
        ]
        .concat();
        assert_eq!(turn(&mut inner, 1, &turn2).0, 64);
        finish(&mut inner);
        settle(&mut inner);

        assert_eq!(
            files(&root2, "dflash2_state").len(),
            2,
            "BP1 (32) and Turn 2 replay (96) must persist while Turn 1 replay (64) is superseded"
        );
        assert_eq!(count(&inner.telemetry.unneeded), 1);
        assert_eq!(count(&inner.telemetry.durable), 2);
        assert!(entry_at(&inner, 32).disk().unwrap().landed);
        assert!(entry_at(&inner, 64).disk().is_none());
        assert!(entry_at(&inner, 96).disk().unwrap().landed);
    }

    // 6. Short-query case (BP2 == replay1 == 64): replay1 carries head=true, so
    //    Turn 2 (replay2=96) does NOT supersede BP2, and Session 2 (longer query)
    //    hits BP2 (64) from SSD after restart.
    {
        let root3 = Root::new();
        let short_u3 = [&USER[..], &prompt(6, 31)].concat();
        let short_t1 = [
            sys.as_slice(),
            &u0_a,
            &u1,
            &u2,
            &short_u3,
            &ASST, // pos 74 -> block 64 == BP2!
            &prompt(2, 32),
        ]
        .concat();
        let short_t2 = [
            &short_t1[..short_t1.len() - 2],
            &prompt(10, 33),
            &USER,
            &prompt(10, 34),
            &ASST, // pos 98 -> replay2 = 96
            &prompt(2, 35),
        ]
        .concat();
        {
            let mut inner = on_disk(make_anchor_inner(), &root3);
            assert_eq!(turn(&mut inner, 1, &short_t1).0, 0);
            finish(&mut inner);
            assert_eq!(turn(&mut inner, 1, &short_t2).0, 64);
            finish(&mut inner);
            settle(&mut inner);
            assert_eq!(files(&root3, "dflash2_state").len(), 3);
            assert_eq!(count(&inner.telemetry.unneeded), 0);
        }
        let mut restarted = on_disk(make_anchor_inner(), &root3);
        let (cached, logits) = turn(&mut restarted, 1, &session2_diff_query);
        assert_eq!(cached, 64, "Session 2 with longer query must hit BP2=64");
        assert_eq!(count(&restarted.telemetry.disk_restored), 1);
        assert_eq!(logits, cold_s2);
        finish(&mut restarted);
    }
}

/// Primes and prefills `tokens` on `seq` and captures its Design B decode
/// checkpoint: the id of the depth-32 checkpoint entry over `tokens`.
fn design_b_checkpoint(
    inner: &mut Inner,
    seq: u32,
    tokens: &[u32],
) -> mlx_core::disk_tier::store::EntryId {
    inner.activate_paged_seq(seq).unwrap();
    let prefix = inner.prime_prefix_state(tokens, true, 32, &[], 0).unwrap();
    let _ = inner
        .paged_prefill(
            tokens,
            &prefix,
            mlx_core::stream::Stream::default(mlx_core::stream::DeviceType::Gpu),
        )
        .unwrap();
    inner.maybe_capture_bf16_decode_checkpoint(seq);
    inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint() && e.tokens() == tokens)
        .expect("a rolling Design B checkpoint at depth 32")
        .id()
}

/// Fix 1 regression: `HybridStateStore::push_entry` trims trailing empty
/// per-block extra keys so Design B BF16 text entries store `extra_keys == &[]`.
/// `promote_bf16_decode_checkpoint_on_close` must re-pad `extra_keys` to
/// `depth / BLOCK_ROWS` before registering KV blocks and handing the chain to
/// `PrefixDisk`, and `Disk::entry_ssd_intact` must pass `pad_keys = true` so
/// landed Design B entries report intact on SSD and restore cleanly after restart.
#[test]
fn design_b_bf16_decode_checkpoint_promotes_and_lands_ssd_intact_despite_trimmed_extra_keys() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let tokens: Vec<u32> = (0..32).map(|i| ((i * 7 + 3) % 64) as u32).collect();

    {
        let mut inner = on_disk(super::lanes::direct_inner(), &root);
        assert!(inner.design_b_bf16_enabled());
        let cp_id = design_b_checkpoint(&mut inner, 1, &tokens);
        assert_eq!(inner.decoder.history.len(), 32);
        assert!(
            inner
                .prefix_states
                .store
                .get(cp_id)
                .unwrap()
                .extra_keys()
                .is_empty(),
            "HybridStateStore::push_entry trims all-empty BF16 extra_keys to &[]"
        );

        // Promote on turn close: must NOT retire, must register blocks & land on SSD.
        let retired_before = inner.prefix_states.counters.retired;
        inner.finalize_paged_turn(true, 0);
        assert_eq!(
            inner.prefix_states.counters.retired, retired_before,
            "turn-close promotion must not retire the Design B checkpoint"
        );
        let promoted = inner
            .prefix_states
            .store
            .get(cp_id)
            .expect("promoted Design B entry must remain in the store");
        assert!(
            !promoted.checkpoint(),
            "promoted Design B entry must become durable Ordinary"
        );
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            promoted.chain().iter().all(|&h| adapter.prefix_cached(h)),
            "all promoted Design B KV blocks must be registered in the prefix cache"
        );

        settle(&mut inner);

        let landed = inner.prefix_states.store.get(cp_id).unwrap();
        let copy = landed
            .disk()
            .expect("promoted Design B entry must have a disk copy after settle");
        assert!(copy.landed && !copy.chain_owed);
        assert!(
            inner.disk.as_ref().unwrap().entry_ssd_intact(landed),
            "entry_ssd_intact must return true for landed Design B entries with trimmed extra_keys"
        );
        assert_eq!(files(&root, "dflash2_state").len(), 1);
    }

    // Restart from SSD and verify a follow-up turn hits the promoted Design B state.
    let mut follow_up = tokens.clone();
    follow_up.extend_from_slice(&[5, 9, 13, 17]);
    let mut restarted = on_disk(super::lanes::direct_inner(), &root);
    assert_eq!(count(&restarted.telemetry.adopted), 1);
    restarted.activate_paged_seq(2).unwrap();
    let resumed = restarted
        .prime_prefix_state(&follow_up, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        resumed.cached, 32,
        "follow-up turn after restart must hit the promoted Design B SSD state"
    );
    assert_eq!(count(&restarted.telemetry.disk_restored), 1);
}

/// Wave 5c regression: under saturated multi-worker concurrency (`open_turns`
/// stays non-empty because peer `seq 2` remains open while `seq 1` finishes),
/// `finalize_paged_turn` -> `close_prefix_turn_with_final` must:
/// 1. expedite `seq 1`'s final state past `DELAY = 10s` on a persistent tier,
/// 2. run `disk.step_now` immediately at turn close (never starving behind
///    `open_turns`), so `DFlash2State` lands on SSD well before `DELAY`,
/// 3. let `seq 1`'s state survive RAM eviction (demoting to disk-only instead
///    of being deleted) and restore from SSD on a follow-up turn.
#[test]
fn saturated_concurrency_expedites_and_persists_final_state_without_waiting_for_idle_or_delay() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(super::lanes::direct_inner(), &root);
    assert!(inner.design_b_bf16_enabled());
    assert_eq!(
        disk(&inner).delay,
        prefix_disk::DELAY,
        "test must keep the full 10s DELAY to verify expedite_point bypasses it"
    );

    // Open two concurrent scheduled turns so `open_turns` stays non-empty
    // throughout `seq 1`'s close (simulating saturated conc=4 workers).
    inner.scheduled_turn_opened(1);
    inner.scheduled_turn_opened(2);
    assert_eq!(inner.open_turns.len(), 2);

    let tokens: Vec<u32> = (0..32).map(|i| ((i * 11 + 5) % 64) as u32).collect();
    let cp_id = design_b_checkpoint(&mut inner, 1, &tokens);

    // Close `seq 1` while peer `seq 2` stays open.
    let started = Instant::now();
    inner.scheduled_turn_closed(1);
    assert!(
        inner.open_turns.contains(&2) && !inner.open_turns.is_empty(),
        "peer seq 2 must remain open while seq 1 closes"
    );
    inner.finalize_paged_turn(true, 0);

    // Final state must be expedited and encoded immediately on turn close —
    // without waiting 10s DELAY and without waiting for `open_turns` to empty.
    assert!(
        disk(&inner).encoded >= 1,
        "turn close under active peer concurrency must expedite and start writing seq 1's final state immediately"
    );

    // Poll `step_disk_now` (NOT `flush_disk`) while `seq 2` remains open until
    // the background writer lands both the state object and its KV chain.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut landed = false;
    while Instant::now() < deadline {
        inner.step_disk_now();
        if let Some(entry) = inner.prefix_states.store.get(cp_id)
            && entry
                .disk()
                .is_some_and(|copy| copy.landed && !copy.chain_owed)
        {
            landed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        landed,
        "seq 1's expedited final state must land on SSD without waiting for idle or flush_disk"
    );
    assert!(
        started.elapsed() < prefix_disk::DELAY,
        "state must land well before DELAY ({:?}), took {:?}",
        prefix_disk::DELAY,
        started.elapsed()
    );
    assert!(
        !inner.open_turns.is_empty(),
        "peer seq 2 must still be open when seq 1's state lands"
    );
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    assert!(
        inner
            .disk
            .as_ref()
            .unwrap()
            .entry_ssd_intact(inner.prefix_states.store.get(cp_id).unwrap()),
        "landed state must report intact on SSD"
    );

    // Evict `cp_id` from RAM (simulating peer pressure) and release seq 1's live row.
    inner.prefix_states.release(cp_id);
    inner.release_scheduled_recurrent_for(1);
    let demoted = inner.prefix_states.store.get(cp_id).expect(
        "SSD-landed state must demote to disk-only on RAM eviction instead of being deleted",
    );
    assert!(demoted.ram().is_none() && demoted.disk().is_some());

    // Follow-up turn `seq 3` (still while `seq 2` is open!) must restore from SSD.
    let mut follow_up = tokens.clone();
    follow_up.extend_from_slice(&[5, 9, 13, 17]);
    inner.activate_paged_seq(3).unwrap();
    let resumed = inner
        .prime_prefix_state(&follow_up, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        resumed.cached, 32,
        "follow-up turn after RAM eviction must restore seq 1's state from SSD"
    );
    assert_eq!(count(&inner.telemetry.disk_restored), 1);

    inner.scheduled_turn_closed(2);
}

/// Codex Fix 2 regression: when Turn 2 closes while Turn 1's state write still
/// owns `PrefixDisk`'s single staging buffer (and peer Turn 3 stays open
/// decoding), Turn 2's expedited checkpoint stays queued at the front of
/// `points` (`due <= now`). Once Turn 1 lands and returns `staging`, driving
/// ONLY the active-CUDA `poll_disk_landings()` tick (without `step_disk_now`,
/// `flush_disk`, or Turn 3 closing) must immediately dispatch Turn 2's queued
/// checkpoint, land it intact on SSD, and let a follow-up turn restore from SSD.
#[test]
fn poll_landings_dispatches_queued_expedited_checkpoint_when_staging_returns() {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(super::lanes::direct_inner(), &root);
    assert!(inner.design_b_bf16_enabled());
    assert_eq!(disk(&inner).delay, prefix_disk::DELAY);

    // Three concurrent scheduled turns; peer `seq 3` stays open throughout.
    inner.scheduled_turn_opened(1);
    inner.scheduled_turn_opened(2);
    inner.scheduled_turn_opened(3);

    let tokens_1: Vec<u32> = (0..32).map(|i| ((i * 5 + 3) % 64) as u32).collect();
    let tokens_2: Vec<u32> = (0..32).map(|i| ((i * 13 + 9) % 64) as u32).collect();

    let cp_1 = design_b_checkpoint(&mut inner, 1, &tokens_1);
    let cp_2 = design_b_checkpoint(&mut inner, 2, &tokens_2);

    // Hold state landings so Turn 1 keeps `self.lane.staging` busy while Turn 2 closes.
    disk_mut(&mut inner).hold_landings(true);

    // Close Turn 1: encodes & starts writing `cp_1`, claiming `staging`.
    inner.activate_paged_seq(1).unwrap();
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);
    assert_eq!(
        disk(&inner).encoded,
        1,
        "Turn 1 close must claim staging and start writing cp_1"
    );

    // Close Turn 2 while `staging` is still held by Turn 1 and peer `seq 3` is open:
    // `cp_2` must be expedited and queued at the front of `points` (`waiting == 1`).
    inner.activate_paged_seq(2).unwrap();
    inner.scheduled_turn_closed(2);
    inner.finalize_paged_turn(true, 0);
    assert_eq!(
        disk(&inner).encoded,
        1,
        "Turn 2 close must leave cp_2 queued while Turn 1 holds staging"
    );
    assert_eq!(
        count(&inner.telemetry.waiting),
        2,
        "waiting must account for in-flight cp_1 plus queued cp_2 in `points`"
    );
    assert!(
        inner
            .prefix_states
            .store
            .get(cp_2)
            .unwrap()
            .disk()
            .is_none(),
        "cp_2 must not have started writing while cp_1 holds staging"
    );

    // Wait until Turn 1's state + both KV blocks have finished writing to disk so
    // releasing `hold_landings` delivers Turn 1's landing cleanly.
    let kv_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < kv_deadline
        && (files(&root, "dflash2_state").is_empty()
            || store(&inner).keys_in(ColdGroup::Kv).len() < 2)
    {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        !files(&root, "dflash2_state").is_empty()
            && store(&inner).keys_in(ColdGroup::Kv).len() >= 2,
        "expected Turn 1 state + 2 KV blocks on disk before releasing landing"
    );

    // Release landings and drive ONLY `poll_disk_landings()` (the active-CUDA
    // mid-decode tick path while peer `seq 3` remains open!).
    disk_mut(&mut inner).hold_landings(false);
    let started = Instant::now();
    let deadline = started + Duration::from_secs(5);
    let mut cp2_intact = false;
    while Instant::now() < deadline {
        inner.poll_disk_landings();
        if let Some(entry) = inner.prefix_states.store.get(cp_2)
            && entry
                .disk()
                .is_some_and(|copy| copy.landed && !copy.chain_owed)
            && inner.disk.as_ref().unwrap().entry_ssd_intact(entry)
        {
            cp2_intact = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        cp2_intact,
        "poll_disk_landings must dispatch queued cp_2 when Turn 1 returns staging and land it intact on SSD"
    );
    assert!(
        started.elapsed() < prefix_disk::DELAY,
        "cp_2 must dispatch and land well before DELAY ({:?}), took {:?}",
        prefix_disk::DELAY,
        started.elapsed()
    );
    assert_eq!(disk(&inner).encoded, 2);
    assert_eq!(files(&root, "dflash2_state").len(), 2);
    assert!(
        inner.open_turns.contains(&3),
        "peer seq 3 must remain open throughout"
    );
    assert!(
        inner
            .disk
            .as_ref()
            .unwrap()
            .entry_ssd_intact(inner.prefix_states.store.get(cp_1).unwrap()),
        "Turn 1's checkpoint must also report intact on SSD"
    );

    // Evict Turn 2 from RAM and verify a follow-up turn restores it from SSD.
    inner.prefix_states.release(cp_2);
    inner.release_scheduled_recurrent_for(2);
    let demoted = inner
        .prefix_states
        .store
        .get(cp_2)
        .expect("Turn 2 SSD-landed state must demote to disk-only on RAM eviction");
    assert!(demoted.ram().is_none() && demoted.disk().is_some());

    let mut follow_up_2 = tokens_2.clone();
    follow_up_2.extend_from_slice(&[7, 11, 15, 19]);
    inner.activate_paged_seq(4).unwrap();
    let resumed = inner
        .prime_prefix_state(&follow_up_2, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        resumed.cached, 32,
        "follow-up turn must restore Turn 2's checkpoint from SSD after RAM eviction"
    );
    assert_eq!(count(&inner.telemetry.disk_restored), 1);

    inner.scheduled_turn_closed(3);
}

/// Derive a `bf16/paged` safetensors fixture widened to production-width
/// `linear_key_head_dim = 32` (divisible by `STATE_CODEC_BLOCK = 32`) so
/// `cell_from_caches` exercises real block-32 symmetric INT8 + BF16 scale
/// quantization (`RecurrentCell::Int8`) end-to-end across RAM and SSD `Q4PS` v5.
fn write_kd32_fixture(dir: &Path) -> config::Config {
    let source = fixture().join("bf16/paged");
    let mut raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
    raw["text_config"]["linear_key_head_dim"] = 32.into();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&raw).unwrap()).unwrap();
    let c = config::Config::parse(&raw).unwrap();
    assert_eq!(
        c.linear_key_head_dim,
        mlx_core::array::state_codec::STATE_CODEC_BLOCK
    );
    let h = c.hidden_size;
    let qkv_width = 2 * c.linear_num_key_heads * c.linear_key_head_dim
        + c.linear_num_value_heads * c.linear_value_head_dim;
    let kc = c.linear_conv_kernel_dim;

    let bytes = std::fs::read(source.join("model.safetensors")).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let data = &bytes[8 + n..];
    let mut tensors: Vec<(String, serde_json::Value, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, meta) in &header {
        if name == "__metadata__" {
            continue;
        }
        let widened = if name.ends_with("linear_attn.conv1d.weight") {
            Some((vec![qkv_width, 1, kc], 0.25f32))
        } else if name.ends_with("linear_attn.in_proj_qkv.weight") {
            Some((vec![qkv_width, h], 0.25f32))
        } else {
            None
        };
        if let Some((shape, scale)) = widened {
            let count: usize = shape.iter().product();
            let seed = name
                .bytes()
                .fold(17u64, |a, b| a.wrapping_mul(31).wrapping_add(b.into()));
            let payload = (0..count as u64)
                .flat_map(|i| {
                    let x = (i.wrapping_add(seed)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
                    let value = ((x % 2001) as f32 / 1000.0 - 1.0) * scale;
                    half::bf16::from_f32(value).to_bits().to_le_bytes()
                })
                .collect();
            tensors.push((name.clone(), "BF16".into(), shape, payload));
        } else {
            let offsets = meta["data_offsets"].as_array().unwrap();
            let (a, b) = (
                offsets[0].as_u64().unwrap() as usize,
                offsets[1].as_u64().unwrap() as usize,
            );
            let shape = meta["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            tensors.push((
                name.clone(),
                meta["dtype"].clone(),
                shape,
                data[a..b].to_vec(),
            ));
        }
    }
    let mut out_header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, payload) in &tensors {
        out_header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + payload.len()],
            }),
        );
        offset += payload.len();
    }
    let mut head = serde_json::to_vec(&out_header).unwrap();
    while !head.len().is_multiple_of(8) {
        head.push(b' ');
    }
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head);
    for (_, _, _, payload) in &tensors {
        file.extend(payload);
    }
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    c
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn softmax_kl(reference: &[f32], approx: &[f32]) -> f64 {
    let probs = |xs: &[f32]| -> Vec<f64> {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let exps: Vec<f64> = xs.iter().map(|&v| (f64::from(v) - m).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    };
    let p = probs(reference);
    let q = probs(approx);
    p.iter()
        .zip(q.iter())
        .filter(|(pv, _)| **pv > 0.0)
        .map(|(&pv, &qv)| pv * (pv / qv.max(1e-30)).ln())
        .sum()
}

/// Codex Finding #3: End-to-end production-width `kd = 32` (`% STATE_CODEC_BLOCK == 0`)
/// prefix-state parity across:
/// 1. Cold prefill + 8 greedy decode steps,
/// 2. RAM prefix-state hit (`RecurrentCell::Int8` stored on every linear layer),
/// 3. SSD `Q4PS` v5 prefix-state hit after restart (RAM-hit == SSD-hit bit-for-bit,
///    and both match cold logits with cosine > 0.999 and tiny max-abs / KL error),
/// 4. `MLX_QWEN4_PREFIX_STATE_FP32=1` opt-out (`RecurrentCell::F32` stored, memory
///    accounting matches FP32, and RAM + SSD hits match cold bit-for-bit).
#[test]
fn kd32_prefix_state_int8_ram_ssd_parity_and_fp32_opt_out() {
    use mlx_core::transformer::KvFormat;

    // Env parser unit checks.
    for val in [
        Some("1"),
        Some("true"),
        Some("TRUE"),
        Some("yes"),
        Some(" Yes "),
    ] {
        assert!(
            decoder::parse_prefix_state_fp32(val),
            "expected true for {val:?}"
        );
    }
    for val in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some("off"),
    ] {
        assert!(
            !decoder::parse_prefix_state_fp32(val),
            "expected false for {val:?}"
        );
    }

    let _host = memory::scoped_fixture_host();
    let fixture_dir = Temp::new();
    let cfg = write_kd32_fixture(&fixture_dir.0);
    let linear_layers: Vec<usize> = (0..cfg.num_hidden_layers)
        .filter(|&i| cfg.linear(i))
        .collect();
    assert!(!linear_layers.is_empty());
    let assert_recurrent = |cell: &prefix_state::Cell, int8: bool, what: &str| {
        for &l in &linear_layers {
            let recurrent = cell.layers[l].recurrent.as_ref();
            assert!(
                if int8 {
                    matches!(recurrent, Some(prefix_state::RecurrentCell::Int8 { .. }))
                } else {
                    matches!(recurrent, Some(prefix_state::RecurrentCell::F32(_)))
                },
                "{what} on linear layer {l}"
            );
        }
    };

    let make_kd32 = || {
        let raw =
            serde_json::from_slice(&std::fs::read(fixture_dir.0.join("config.json")).unwrap())
                .unwrap();
        let mut c = config::Config::parse(&raw).unwrap();
        c.kv_format = KvFormat::Bf16;
        let store = weights::Store::open_fixture(&fixture_dir.0, None).unwrap();
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
        decoder.paged = Some(paged::create_fixture(&c).unwrap());
        reuse_over(inner_over(decoder, vision, true))
    };

    let a = prompt(100, 1);
    let b = fork(&a, 98, 110, 2);

    // 1. Cold prefill + 8 greedy decode steps.
    let (cold_logits, cold_steps) = cold_on(make_kd32(), &b);

    // 2. Default mode (block-32 INT8 ON): RAM hit + SSD Q4PS v5 roundtrip hit.
    // Keep `root` alive into step 4 so switching INT8 -> FP32 reopens the SAME
    // SSD cache root and verifies fingerprint isolation + clean republish.
    let root = Root::new();
    let int8_fingerprint = {
        let _int8_default = decoder::scoped_prefix_state_fp32(false);
        let [_, fp32_rec, _, _] = memory::row_state_parts(&cfg);
        assert!(
            memory::cached_recurrent_bytes(&cfg) < fp32_rec,
            "default kd=32 cached_recurrent_bytes must use INT8 block-32 sizing"
        );

        let (ram_logits, ram_steps) = {
            let mut inner = on_disk(make_kd32(), &root);
            assert_eq!(turn(&mut inner, 1, &a).0, 0);
            finish(&mut inner);

            let cell = entry_at(&inner, 96).ram().expect("RAM state at row 96");
            assert_recurrent(cell, true, "default kd=32 must store RecurrentCell::Int8");

            // RAM prefix-state hit (same process, zero disk restore).
            let (cached, logits) = turn(&mut inner, 2, &b);
            assert_eq!(cached, 96);
            assert_eq!(count(&inner.telemetry.disk_restored), 0);
            let steps = greedy(&mut inner, &logits, 8);
            finish(&mut inner);
            settle(&mut inner);
            assert_eq!(files(&root, "dflash2_state").len(), 1);
            (logits, steps)
        };

        // 3. SSD Q4PS v5 prefix-state hit after restart.
        let mut restarted = on_disk(make_kd32(), &root);
        let int8_fp = disk(&restarted).tier().state_fingerprint;
        assert_eq!(count(&restarted.telemetry.adopted), 1);
        assert!(entry_at(&restarted, 96).ram().is_none());
        let (cached, ssd_logits) = turn(&mut restarted, 1, &b);
        assert_eq!(cached, 96);
        assert_eq!(count(&restarted.telemetry.disk_restored), 1);
        assert_eq!(store(&restarted).stats().corruptions, 0);
        let restored_cell = entry_at(&restarted, 96)
            .ram()
            .expect("restored RAM copy after SSD read");
        assert_recurrent(
            restored_cell,
            true,
            "SSD Q4PS v5 restore must preserve RecurrentCell::Int8",
        );
        let ssd_steps = greedy(&mut restarted, &ssd_logits, 8);

        // RAM hit == SSD hit bit-for-bit!
        assert_eq!(
            ram_logits, ssd_logits,
            "kd=32 RAM vs SSD first logits must match bit-for-bit"
        );
        assert_eq!(
            ram_steps, ssd_steps,
            "kd=32 RAM vs SSD 8 greedy steps must match bit-for-bit"
        );

        // Both match cold logits tightly (cosine > 0.999, low max abs & KL).
        let cos = cosine_sim(&cold_logits, &ram_logits);
        let kl = softmax_kl(&cold_logits, &ram_logits);
        let max_abs = cold_logits
            .iter()
            .zip(ram_logits.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(cos > 0.999, "kd=32 INT8 prefix cosine {cos} <= 0.999");
        assert!(kl < 1e-3, "kd=32 INT8 prefix KL {kl} >= 1e-3");
        assert!(max_abs < 0.1, "kd=32 INT8 prefix max_abs {max_abs} >= 0.1");
        for (step_idx, (c_row, r_row)) in cold_steps.iter().zip(ram_steps.iter()).enumerate() {
            let step_cos = cosine_sim(c_row, r_row);
            let step_kl = softmax_kl(c_row, r_row);
            assert!(
                step_cos > 0.999,
                "kd=32 INT8 decode step {step_idx} cosine {step_cos} <= 0.999"
            );
            assert!(
                step_kl < 1e-3,
                "kd=32 INT8 decode step {step_idx} KL {step_kl} >= 1e-3"
            );
        }
        int8_fp
    };

    // 4. `MLX_QWEN4_PREFIX_STATE_FP32=1` opt-out reopening the SAME SSD cache
    //    root: fingerprint must differ from INT8, 0 INT8 cells may be adopted,
    //    republishing under FP32 succeeds, and a second FP32 restart restores
    //    FP32 bit-exact!
    {
        let _fp32 = decoder::scoped_prefix_state_fp32(true);
        let [conv, fp32_rec, ple, _] = memory::row_state_parts(&cfg);
        assert_eq!(memory::cached_recurrent_bytes(&cfg), fp32_rec);
        assert_eq!(memory::state_cell_bytes(&cfg), conv + fp32_rec + ple);

        let fn_cfg = memory::flash_next_config();
        let [fn_conv, fn_fp32_rec, fn_ple, _] = memory::row_state_parts(&fn_cfg);
        assert_eq!(memory::cached_recurrent_bytes(&fn_cfg), fn_fp32_rec);
        assert_eq!(
            memory::state_cell_bytes(&fn_cfg),
            fn_conv + fn_fp32_rec + fn_ple
        );

        {
            let mut inner = on_disk(make_kd32(), &root);
            assert_ne!(
                disk(&inner).tier().state_fingerprint,
                int8_fingerprint,
                "FP32 opt-out must produce a distinct persistent fingerprint from INT8"
            );
            assert_eq!(
                count(&inner.telemetry.adopted),
                0,
                "switching INT8 -> FP32 on the same SSD root must adopt 0 INT8 cells"
            );
            assert_eq!(turn(&mut inner, 1, &a).0, 0);
            finish(&mut inner);
            let cell = entry_at(&inner, 96)
                .ram()
                .expect("FP32 RAM state at row 96");
            assert_recurrent(
                cell,
                false,
                "MLX_QWEN4_PREFIX_STATE_FP32=1 must store RecurrentCell::F32",
            );
            let (cached, ram_fp32_logits) = turn(&mut inner, 2, &b);
            assert_eq!(cached, 96);
            let ram_fp32_steps = greedy(&mut inner, &ram_fp32_logits, 8);
            assert_eq!(
                ram_fp32_logits, cold_logits,
                "FP32 opt-out RAM logits must equal cold bit-for-bit"
            );
            assert_eq!(
                ram_fp32_steps, cold_steps,
                "FP32 opt-out RAM steps must equal cold bit-for-bit"
            );
            finish(&mut inner);
            settle(&mut inner);
        }

        let mut restarted = on_disk(make_kd32(), &root);
        assert_eq!(count(&restarted.telemetry.adopted), 1);
        let (cached, ssd_fp32_logits) = turn(&mut restarted, 1, &b);
        assert_eq!(cached, 96);
        assert_eq!(count(&restarted.telemetry.disk_restored), 1);
        let restored = entry_at(&restarted, 96).ram().unwrap();
        assert_recurrent(
            restored,
            false,
            "FP32 opt-out SSD restore must preserve RecurrentCell::F32",
        );
        let ssd_fp32_steps = greedy(&mut restarted, &ssd_fp32_logits, 8);
        assert_eq!(
            ssd_fp32_logits, cold_logits,
            "FP32 opt-out SSD logits must equal cold bit-for-bit"
        );
        assert_eq!(
            ssd_fp32_steps, cold_steps,
            "FP32 opt-out SSD steps must equal cold bit-for-bit"
        );
    }
}

#[test]
fn entry_ssd_intact_caches_on_same_epoch_and_invalidates_on_removal_or_draft_change() {
    let _host = memory::scoped_fixture_host();
    let a = prompt(100, 1);

    let padded_keys =
        |entry: &mlx_core::disk_tier::store::Entry<prefix_state::Cell>| -> Vec<Vec<u64>> {
            let blocks = entry.depth() / prefix_state::BLOCK_ROWS;
            (0..blocks)
                .map(|i| entry.extra_keys().get(i).cloned().unwrap_or_default())
                .collect()
        };

    // 1. Same-epoch cache hit, expect_draft (None -> Some(GRID)) isolation,
    //    and immediate invalidation on HybridDraft segment removal.
    {
        let root = Root::new();
        let mut inner = on_disk(reuse_inner(), &root);
        let (_, begun, _) = speculative_turn(&mut inner, &a);
        assert!(begun);
        finish(&mut inner);
        inner.release_scheduled_speculation(1);
        settle(&mut inner);

        let entry = entry_at(&inner, 96);
        let copy = entry.disk().expect("settled state must have disk copy");
        assert!(copy.landed && !copy.chain_owed);

        let keys = padded_keys(entry);
        let draft_keys = disk(&inner)
            .chain_whole(
                entry.tokens(),
                &keys,
                entry.salt(),
                entry.depth(),
                inner.decoder.paged.as_ref().unwrap(),
                Some(GRID),
            )
            .expect("settled speculative turn must have intact draft segments");
        assert_eq!(draft_keys.len(), 2);

        // First call populates the intact cache; second call at the same epoch hits.
        assert!(disk(&inner).entry_ssd_intact(entry));
        assert_eq!(disk(&inner).intact_cache_misses(), 1);
        assert_eq!(disk(&inner).intact_cache_hits(), 0);

        assert!(disk(&inner).entry_ssd_intact(entry));
        assert_eq!(disk(&inner).intact_cache_misses(), 1);
        assert_eq!(disk(&inner).intact_cache_hits(), 1);

        // Remove one HybridDraft segment -> advances ColdCacheManager::removal_epoch.
        let epoch_before = store(&inner)
            .removal_epoch()
            .expect("cold-cache index lock must not be poisoned");
        assert!(store(&inner).remove(&draft_keys[0]));
        assert!(
            store(&inner)
                .removal_epoch()
                .is_some_and(|e| e > epoch_before)
        );

        // Checking with `draft_window = None` (expect_draft == false) still succeeds
        // and caches `(copy.key, 96, None)` at the new epoch.
        assert!(disk(&inner).chain_ssd_intact(
            copy.key,
            entry.tokens(),
            entry.extra_keys(),
            entry.salt(),
            entry.depth(),
            None,
        ));
        assert_eq!(disk(&inner).intact_cache_misses(), 2);
        assert_eq!(disk(&inner).intact_cache_hits(), 1);

        assert!(disk(&inner).chain_ssd_intact(
            copy.key,
            entry.tokens(),
            entry.extra_keys(),
            entry.salt(),
            entry.depth(),
            None,
        ));
        assert_eq!(disk(&inner).intact_cache_misses(), 2);
        assert_eq!(disk(&inner).intact_cache_hits(), 2);

        // Transitioning expect_draft false -> true at the SAME epoch must NOT hit
        // the `None` cache entry and must report `false` because draft_keys[0] is gone.
        assert!(
            !disk(&inner).entry_ssd_intact(entry),
            "expect_draft=true must miss the expect_draft=false cache entry and detect missing draft segment"
        );
        assert_eq!(disk(&inner).intact_cache_misses(), 3);
        assert_eq!(disk(&inner).intact_cache_hits(), 2);
    }

    // 2. Removing a single KV block immediately invalidates the cached intact verdict.
    {
        let root = Root::new();
        let mut inner = on_disk(reuse_inner(), &root);
        let (_, begun, _) = speculative_turn(&mut inner, &a);
        assert!(begun);
        finish(&mut inner);
        inner.release_scheduled_speculation(1);
        settle(&mut inner);

        let entry = entry_at(&inner, 96);
        let keys = padded_keys(entry);
        let kv_keys = prefix_disk::chain(
            ColdGroup::Kv,
            disk(&inner).fingerprint(),
            entry.tokens(),
            &keys,
            entry.salt(),
            3,
        );
        assert_eq!(kv_keys.len(), 3);

        assert!(disk(&inner).entry_ssd_intact(entry));
        assert!(disk(&inner).entry_ssd_intact(entry));
        assert_eq!(disk(&inner).intact_cache_misses(), 1);
        assert_eq!(disk(&inner).intact_cache_hits(), 1);

        assert!(store(&inner).remove(&kv_keys[1]));
        assert!(
            !disk(&inner).entry_ssd_intact(entry),
            "evicting a KV block must invalidate intact_cache immediately"
        );
        assert_eq!(disk(&inner).intact_cache_misses(), 2);
        assert_eq!(disk(&inner).intact_cache_hits(), 1);
    }

    // 3. Removing the DFlash2State object immediately invalidates the cached intact verdict.
    {
        let root = Root::new();
        let mut inner = on_disk(reuse_inner(), &root);
        let (_, begun, _) = speculative_turn(&mut inner, &a);
        assert!(begun);
        finish(&mut inner);
        inner.release_scheduled_speculation(1);
        settle(&mut inner);

        let entry = entry_at(&inner, 96);
        let state_key = entry.disk().unwrap().key;

        assert!(disk(&inner).entry_ssd_intact(entry));
        assert!(disk(&inner).entry_ssd_intact(entry));
        assert_eq!(disk(&inner).intact_cache_misses(), 1);
        assert_eq!(disk(&inner).intact_cache_hits(), 1);

        assert!(store(&inner).remove(&state_key));
        assert!(
            !disk(&inner).entry_ssd_intact(entry),
            "evicting the state object must invalidate intact_cache immediately"
        );
        assert_eq!(disk(&inner).intact_cache_misses(), 2);
        assert_eq!(disk(&inner).intact_cache_hits(), 1);
    }
}

/// Regression test: while a background removal/eviction has ALREADY unlinked a
/// KV block on disk and has NOT yet de-indexed it / released `index.lock()`,
/// `entry_ssd_intact` MUST NOT return a stale cached `true` — it must block
/// behind the index lock until de-indexing finishes, observe the bumped
/// `removal_epoch`, and return `false`.
#[test]
fn entry_ssd_intact_blocks_behind_in_progress_unlink_before_deindex() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};

    let _host = memory::scoped_fixture_host();
    let a = prompt(100, 1);
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let (_, begun, _) = speculative_turn(&mut inner, &a);
    assert!(begun);
    finish(&mut inner);
    inner.release_scheduled_speculation(1);
    settle(&mut inner);

    let entry = entry_at(&inner, 96);
    let blocks = entry.depth() / prefix_state::BLOCK_ROWS;
    let keys: Vec<Vec<u64>> = (0..blocks)
        .map(|i| entry.extra_keys().get(i).cloned().unwrap_or_default())
        .collect();
    let kv_keys = prefix_disk::chain(
        ColdGroup::Kv,
        disk(&inner).fingerprint(),
        entry.tokens(),
        &keys,
        entry.salt(),
        blocks,
    );
    assert_eq!(kv_keys.len(), 3);

    // Warm `intact_cache` and prove a same-epoch cache hit.
    assert!(disk(&inner).entry_ssd_intact(entry));
    assert!(disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 1);
    assert_eq!(disk(&inner).intact_cache_hits(), 1);

    let mgr = store(&inner);
    let victim_key = kv_keys[1];
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let entered_tx = std::sync::Mutex::new(Some(entered_tx));
    let release_rx = std::sync::Mutex::new(Some(release_rx));
    mgr.set_after_unlink_before_deindex_hook_for_test(Some(Box::new(move || {
        if let Some(tx) = entered_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        if let Some(rx) = release_rx.lock().unwrap().take() {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        }
    })));

    let remover_mgr = Arc::clone(&mgr);
    let remover = std::thread::spawn(move || remover_mgr.remove(&victim_key));

    // Wait until the victim KV block is ALREADY unlinked on disk while `remove`
    // still holds `shared.index.lock()` before de-indexing.
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("background remove must reach after-unlink-before-deindex hook");

    let released = Arc::new(AtomicBool::new(false));
    let released_for_timer = Arc::clone(&released);
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(40));
        released_for_timer.store(true, Ordering::Release);
        let _ = release_tx.send(());
    });

    // Must block until `releaser` unblocks `remover` and de-indexing bumps
    // `removal_epoch`, then return `false` instead of a stale cached `true`.
    let intact = disk(&inner).entry_ssd_intact(entry);
    let saw_release = released.load(Ordering::Acquire);

    let removed = remover.join().expect("remover thread must not panic");
    releaser.join().expect("releaser thread must not panic");
    mgr.set_after_unlink_before_deindex_hook_for_test(None);

    assert!(removed, "background remove must succeed");
    assert!(
        saw_release,
        "entry_ssd_intact must block behind in-progress unlink rather than returning a stale cached verdict before de-index"
    );
    assert!(
        !intact,
        "entry_ssd_intact must return false after the in-progress unlink finishes"
    );
    assert_eq!(disk(&inner).intact_cache_misses(), 2);
    assert_eq!(disk(&inner).intact_cache_hits(), 1);
}

/// Optimization B regression: outside an exclusive chat barrier
/// (`in_chat_barrier == false`), `plan_state_room_victims` evicts an idle
/// parked row (LRU) to preserve non-durable RAM prefix states instead of
/// dropping them (`dropped_memory == 0`), NEVER evicts sequences in
/// `active_scheduled_seqs`, `open_turns`, or `ssd_kv_owner`, does NOT grow
/// `evicted_barrier_seqs` outside a barrier, and `release_scheduled_recurrent_for`
/// on a parked victim does NOT wipe `active_seq`'s live running taps or rotary
/// tables.
#[test]
fn state_room_outside_barrier_evicts_idle_row_and_protects_active_lanes_and_taps() {
    use mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes;
    let _host = memory::scoped_fixture_host();
    let mut inner = reuse_inner();
    assert!(!inner.in_chat_barrier);
    assert!(inner.disk.is_none());

    // Park 3 idle peers (seqs 1, 2, 3) in LRU order 1 < 2 < 3, each publishing
    // a non-durable RAM prefix state at depth 32.
    for seq in 1..=3u32 {
        turn(&mut inner, seq, &prompt(60, seq));
        finish(&mut inner);
    }
    inner.activate_paged_seq(4).unwrap();
    assert_eq!(inner.rows.len(), 3);
    assert_eq!(inner.active_seq, Some(4));
    assert_eq!(inner.prefix_states.store.entries().count(), 3);
    assert_eq!(inner.prefix_states.counters.dropped_memory, 0);

    let need = memory::state_bytes(&inner.decoder.config, 32, GRID as u64, inner.has_mtp)
        + lineage_bytes(32, 1);
    let held_prefix = inner.prefix_states.bytes();
    let cur_room = inner.state_room();
    let room_after_1 = inner.projected_state_room_excluding(&[1]);
    assert!(
        room_after_1 > cur_room,
        "evicting idle row 1 must increase state_room"
    );
    let gain = room_after_1 - cur_room;
    assert!(
        gain >= 1,
        "row eviction gain must cover the 1-byte shortfall"
    );

    // Tighten dynamic_budget_bytes so current `state_room()` is 1 byte too small
    // to fit `need` without dropping a non-durable RAM prefix state, while
    // evicting a single idle parked row fits all existing + new RAM states
    // losslessly (`dropped_memory == 0`).
    let target_room = held_prefix + need - 1;
    assert!(
        cur_room >= target_room,
        "fixture dynamic budget must start above target_room"
    );
    inner.memory_plan.dynamic_budget_bytes -= cur_room - target_room;
    assert_eq!(inner.state_room(), target_room);
    assert!(inner.projected_state_room_excluding(&[1]) >= held_prefix + need);

    // 1. Outside barrier (`in_chat_barrier == false`), planner evicts LRU idle
    //    row 1 to keep all 3 non-durable RAM prefix states intact.
    let (idle_victims, state_victims, _) = inner.plan_state_room_victims(4, need).unwrap();
    assert_eq!(idle_victims, vec![1]);
    assert!(
        state_victims.is_empty(),
        "evicting idle row 1 must avoid dropping any non-durable RAM prefix state"
    );

    // 2. `active_scheduled_seqs` protects seq 1 -> planner skips 1 and picks 2.
    inner.set_active_scheduled_seqs(&[1]);
    let (idle_victims, state_victims, _) = inner.plan_state_room_victims(4, need).unwrap();
    assert_eq!(idle_victims, vec![2]);
    assert!(state_victims.is_empty());

    // 3. `open_turns` protects seq 2 -> planner skips 1 and 2 and picks 3.
    inner.scheduled_turn_opened(2);
    let (idle_victims, state_victims, _) = inner.plan_state_room_victims(4, need).unwrap();
    assert_eq!(idle_victims, vec![3]);
    assert!(state_victims.is_empty());

    // 4. Protecting all 3 peers prevents ANY idle row eviction and falls back
    //    to the direct lossy RAM plan.
    inner.set_active_scheduled_seqs(&[1, 3]);
    let (idle_victims, state_victims, _) = inner.plan_state_room_victims(4, need).unwrap();
    assert!(
        idle_victims.is_empty(),
        "must never evict sequences in active_scheduled_seqs or open_turns"
    );
    assert!(
        !state_victims.is_empty(),
        "when no idle rows are evictable, must fall back to direct RAM eviction"
    );

    // 5. `scheduled_turn_closed(1)` clears seq 1 from `active_scheduled_seqs`
    //    so seq 1 immediately becomes eligible again.
    inner.scheduled_turn_closed(1);
    let (idle_victims, state_victims, _) = inner.plan_state_room_victims(4, need).unwrap();
    assert_eq!(idle_victims, vec![1]);
    assert!(state_victims.is_empty());

    // 6. `ssd_kv_owner` also protects seq 1.
    inner.ssd_kv_owner = Some((1, 0));
    let (idle_victims, _, _) = inner.plan_state_room_victims(4, need).unwrap();
    assert!(
        !idle_victims.contains(&1),
        "must never evict active ssd_kv_owner"
    );
    inner.ssd_kv_owner = None;

    // 7. End-to-end turn 4 publication outside barrier: actually evicts idle
    //    row 1, keeps protected peers 2 and 3, preserves ALL 4 non-durable RAM
    //    prefix states (`dropped_memory == 0`), and leaves `evicted_barrier_seqs`
    //    empty outside barrier!
    let _ = turn(&mut inner, 4, &prompt(60, 4));
    assert!(
        !inner.rows.contains_key(&1),
        "idle row 1 must be evicted during turn 4 prefix publication"
    );
    assert!(
        inner.rows.contains_key(&2) && inner.rows.contains_key(&3),
        "open_turns (seq 2) and active_scheduled_seqs (seq 3) must remain intact"
    );
    assert_eq!(
        inner.prefix_states.counters.dropped_memory, 0,
        "evicting idle row 1 must prevent dropping any non-durable RAM prefix state"
    );
    assert_eq!(
        inner.prefix_states.store.entries().count(),
        4,
        "all 4 non-durable RAM prefix states must survive"
    );
    assert!(
        inner.evicted_barrier_seqs.is_empty(),
        "evicting idle rows outside chat barrier must not push to evicted_barrier_seqs"
    );

    // 8. `release_scheduled_recurrent_for(victim)` on a parked peer (seq 2)
    //    must NOT wipe `active_seq == Some(4)`'s live running taps or rotary tables,
    //    while releasing `active_seq` itself (seq 4) DOES clear both.
    assert_eq!(inner.active_seq, Some(4));
    inner
        .decoder
        .seed_running_tap_and_rotary_for_test()
        .unwrap();
    let (taps_before, rotary_before) = inner.decoder.running_taps_and_rotary_live_for_test();
    assert!(taps_before && rotary_before >= 1);
    inner.release_scheduled_recurrent_for(2);
    assert!(
        !inner.rows.contains_key(&2),
        "victim seq 2 must be removed from parked rows"
    );
    assert_eq!(
        inner.active_seq,
        Some(4),
        "releasing parked victim 2 must keep seq 4 active"
    );
    assert_eq!(
        inner.decoder.running_taps_and_rotary_live_for_test(),
        (true, rotary_before),
        "releasing parked victim 2 must NOT wipe active seq 4's live taps or rotary tables"
    );
    inner.release_scheduled_recurrent_for(4);
    assert_eq!(inner.active_seq, None);
    assert_eq!(
        inner.decoder.running_taps_and_rotary_live_for_test(),
        (false, 0),
        "releasing active seq 4 itself must pause taps and clear rotary tables"
    );
}

/// Live-headroom planning never speculatively credits un-evicted idle rows
/// against `state_fits_live_for_store` (preventing SSD staging preflight and
/// shared multi-lane Metal GDN buffers from over-crediting live headroom):
/// 1. When live headroom is tight (below `need` alone, even with populated idle
///    rows present), `plan_state_room_with_live` does NOT over-credit the idle
///    row — it cleanly falls back to the direct RAM-only replacement plan
///    instead of failing `refused_live` or crossing the live ceiling.
/// 2. When live headroom covers `need` (normal headroom), `plan_state_room_with_live`
///    picks the lossless idle-row plan (`dropped_memory == 0`).
/// 3. When live headroom cannot cover even `need - direct_freed` (synthetic
///    OOM), publication returns `RefusedLive` (`refused_live += 1`,
///    `refused_room == 0`) without evicting any idle rows or RAM states.
#[test]
fn state_room_tight_live_headroom_falls_back_to_ram_plan_without_idle_credit() {
    use mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes;
    let _host = memory::scoped_fixture_host();
    let mut inner = reuse_inner();
    assert!(!inner.in_chat_barrier);
    assert!(inner.disk.is_none());

    // Park 3 populated idle text peers (seqs 1, 2, 3), each publishing a
    // non-durable RAM prefix state at depth 32.
    for seq in 1..=3u32 {
        turn(&mut inner, seq, &prompt(60, seq));
        finish(&mut inner);
    }
    inner.activate_paged_seq(4).unwrap();
    assert_eq!(inner.rows.len(), 3);
    assert_eq!(inner.prefix_states.store.entries().count(), 3);
    assert!(
        inner.rows[&1]
            .caches
            .iter()
            .flat_map(mlx_core::models::qwen4_exp::decoder::LayerCache::arrays)
            .count()
            > 0,
        "parked idle row 1 must be populated with live cache arrays"
    );

    let cell_bytes = memory::state_bytes(&inner.decoder.config, 32, GRID as u64, inner.has_mtp);
    let need = cell_bytes + lineage_bytes(32, 1);
    let held_prefix = inner.prefix_states.bytes();
    let cur_room = inner.state_room();
    let target_room = held_prefix + need - 1;
    assert!(cur_room >= target_room);
    inner.memory_plan.dynamic_budget_bytes -= cur_room - target_room;
    assert_eq!(inner.state_room(), target_room);

    // Room-only planning selects populated LRU idle row 1 with `ram_freed == 0`.
    let (room_idle, room_states, room_freed) = inner.plan_state_room_victims(4, need).unwrap();
    assert_eq!(room_idle, vec![1]);
    assert!(room_states.is_empty());
    assert_eq!(room_freed, 0);

    let base_host = memory::fixture_host();
    let floor = if inner.decoder.weights.plan.use_direct_turn_floor() {
        memory::DIRECT_TURN_FLOOR
    } else {
        memory::system_reserve(base_host.physical)
    };
    let tight_host = memory::HostMemory {
        // On CUDA (`!host_has_metal()`), `state_fits_live_for_store` credits
        // MLX's warm `BufferCache` against `floor + host_net` while still
        // permitting zero-net (`cell_net == 0`) RAM replacements down to
        // `CUDA_LIVE_MIN_FREE` (1 GiB). Because hysteresis `trim_cache` keeps
        // prefill buffers warm instead of wiping the cache to 0, setting
        // `free = 1 GiB` keeps `free + cache_bytes << floor + need` across the
        // prefill while keeping zero-net RAM replacement allowed.
        free: if mlx_core::accelerator::host_has_metal() {
            floor + need - 1
        } else {
            1 << 30
        },
        file: 0,
        ..base_host
    };

    // 1. Tight live headroom (1 byte below `floor + need`) WITH populated idle
    //    rows present: must NOT speculatively credit idle row 1's live bytes;
    //    must cleanly fall back to the direct RAM-only plan (`ram_freed >= need`)
    //    without `refused_live` and without evicting idle row 1.
    let published_before = inner.prefix_states.counters.published;
    {
        let _tight = memory::scoped_test_host(tight_host);
        mlx_core::array::clear_cache();
        assert!(
            !inner.state_fits_live_for_store(need, need, cell_bytes),
            "tight_host must reject uncredited `need`"
        );
        assert!(
            inner.state_fits_live_for_store(0, 0, 0),
            "tight_host must accept zero-net RAM replacement"
        );
        let _ = turn(&mut inner, 4, &prompt(60, 4));
    }
    assert_eq!(
        inner.prefix_states.counters.refused_live, 0,
        "tight live headroom must fall back to the RAM-only plan instead of failing refused_live"
    );
    assert_eq!(inner.prefix_states.counters.refused_room, 0);
    assert_eq!(
        inner.prefix_states.counters.published,
        published_before + 1,
        "turn 4 must publish via the direct RAM-only fallback plan"
    );
    assert_eq!(
        inner.prefix_states.counters.dropped_memory, 1,
        "RAM-only fallback must drop 1 non-durable RAM state instead of over-crediting idle row 1"
    );
    assert!(
        inner.rows.contains_key(&1),
        "populated idle row 1 must NOT be evicted when falling back to the RAM-only plan"
    );
    assert_eq!(inner.rows.len(), 3);
    finish(&mut inner);

    // 2. Normal live headroom covering `need` (default fixture host): release
    //    seq 4 so total live rows stay within `LANES` (4), re-tighten
    //    `state_room`, and confirm publication picks the lossless idle-row plan
    //    (`dropped_memory` unchanged, LRU idle row 1 evicted).
    inner.release_scheduled_cache(4).unwrap();
    inner.release_scheduled_recurrent_for(4);
    inner.activate_paged_seq(5).unwrap();
    assert_eq!(inner.rows.len(), 3);
    let held_prefix = inner.prefix_states.bytes();
    let cur_room = inner.state_room();
    let target_room = held_prefix + need - 1;
    if cur_room > target_room {
        inner.memory_plan.dynamic_budget_bytes -= cur_room - target_room;
    } else {
        inner.memory_plan.dynamic_budget_bytes += target_room - cur_room;
    }
    assert_eq!(inner.state_room(), target_room);
    assert!(
        inner.state_fits_live_for_store(need, need, cell_bytes),
        "normal fixture host must cover `need`"
    );
    let dropped_before = inner.prefix_states.counters.dropped_memory;
    let entries_before = inner.prefix_states.store.entries().count();
    let _ = turn(&mut inner, 5, &prompt(60, 5));
    assert_eq!(inner.prefix_states.counters.refused_live, 0);
    assert_eq!(inner.prefix_states.counters.refused_room, 0);
    assert_eq!(
        inner.prefix_states.counters.dropped_memory, dropped_before,
        "normal headroom must pick the lossless idle-row plan with zero additional RAM drops"
    );
    assert!(
        !inner.rows.contains_key(&1),
        "LRU idle row 1 must be evicted under the lossless idle-row plan"
    );
    assert_eq!(
        inner.prefix_states.store.entries().count(),
        entries_before + 1,
        "all existing plus new non-durable RAM prefix states must survive"
    );
    finish(&mut inner);

    // 3. Synthetic OOM (`free == 0, file == 0`): live headroom cannot cover
    //    even `need - direct_freed`, so publication must increment
    //    `refused_live` (never `refused_room`) and leave both idle rows and RAM
    //    states untouched.
    inner.release_scheduled_cache(5).unwrap();
    inner.release_scheduled_recurrent_for(5);
    inner.activate_paged_seq(6).unwrap();
    let held_prefix = inner.prefix_states.bytes();
    let cur_room = inner.state_room();
    let target_room = held_prefix + need - 1;
    if cur_room > target_room {
        inner.memory_plan.dynamic_budget_bytes -= cur_room - target_room;
    } else {
        inner.memory_plan.dynamic_budget_bytes += target_room - cur_room;
    }
    assert_eq!(inner.state_room(), target_room);
    let refused_live_before = inner.prefix_states.counters.refused_live;
    let refused_room_before = inner.prefix_states.counters.refused_room;
    let dropped_before = inner.prefix_states.counters.dropped_memory;
    let published_before = inner.prefix_states.counters.published;
    let rows_before = inner.rows.len();
    let entries_before = inner.prefix_states.store.entries().count();
    {
        let _oom = memory::scoped_test_host(memory::HostMemory {
            free: 0,
            file: 0,
            ..base_host
        });
        let _ = turn(&mut inner, 6, &prompt(60, 6));
    }
    assert!(
        inner.prefix_states.counters.refused_live > refused_live_before,
        "OOM must increment refused_live"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_room, refused_room_before,
        "live refusal must not be miscounted as refused_room"
    );
    assert_eq!(inner.prefix_states.counters.dropped_memory, dropped_before);
    assert_eq!(inner.prefix_states.counters.published, published_before);
    assert_eq!(inner.rows.len(), rows_before);
    assert_eq!(inner.prefix_states.store.entries().count(), entries_before);
}

/// Opportunistic `state_room` reclaim MUST skip parked image/media rows (both
/// Shape 1 completed parked image rows carrying `media_digests` / M-RoPE and
/// Shape 2 parked `media_specs` sessions) so follow-up text turns never lose
/// their live row / KV table without resending images:
/// 1. Picks a non-media idle text peer over older LRU parked image rows.
/// 2. Falls back to the direct RAM-only plan when only image rows are idle.
/// 3. Declines with `RefusedRoom` when `state_room < need` and only image rows
///    are idle, leaving parked image sessions completely intact.
/// 4. Leaves hard owner-capacity `evict_excess_idle_rows` unchanged.
#[test]
fn state_room_opportunistic_reclaim_skips_parked_image_rows() {
    use mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes;
    let _host = memory::scoped_fixture_host();
    let mut inner = reuse_inner();
    assert!(!inner.in_chat_barrier);
    assert!(inner.disk.is_none());

    // Park seq 1 as a completed Shape 1 image row (`DecoderState::has_media()`,
    // no `media_specs` entry).
    turn(&mut inner, 1, &prompt(60, 1));
    finish(&mut inner);
    inner.decoder.media_digests = vec![[0x1111, 0x2222, 0x3333, 0x4444]];

    // Park seq 2 and attach a Shape 2 `media_specs` entry after parking.
    turn(&mut inner, 2, &prompt(60, 2));
    finish(&mut inner);
    let img = image::RgbImage::from_pixel(32, 32, image::Rgb([12, 34, 56]));
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    let (_, spec) = media::plan_cached_media_prefix(&[1, 2, IMAGE_TOKEN_ID as u32, 3], &[png])
        .expect("plan_cached_media_prefix for 32x32 PNG");

    // Park seq 3 as a plain non-media text peer (newest LRU).
    turn(&mut inner, 3, &prompt(60, 3));
    finish(&mut inner);
    inner.activate_paged_seq(4).unwrap();
    inner.media_specs.insert(2, spec);

    assert_eq!(inner.rows.len(), 3);
    assert!(inner.seq_has_media(1) && !inner.media_specs.contains_key(&1));
    assert!(inner.seq_has_media(2) && inner.media_specs.contains_key(&2));
    assert!(!inner.seq_has_media(3));

    let need = memory::state_bytes(&inner.decoder.config, 32, GRID as u64, inner.has_mtp)
        + lineage_bytes(32, 1);
    let held_prefix = inner.prefix_states.bytes();
    let cur_room = inner.state_room();
    let target_room = held_prefix + need - 1;
    assert!(cur_room >= target_room);
    inner.memory_plan.dynamic_budget_bytes -= cur_room - target_room;
    assert_eq!(inner.state_room(), target_room);

    // 1. Planner skips BOTH older LRU parked image rows (1 and 2) and picks
    //    the non-media idle text peer (seq 3) losslessly.
    let (idle_victims, state_victims, _) = inner.plan_state_room_victims(4, need).unwrap();
    assert_eq!(
        idle_victims,
        vec![3],
        "must skip parked image rows 1 (DecoderState::has_media) and 2 (media_specs) and pick text peer 3"
    );
    assert!(state_victims.is_empty());

    // 2. Protecting text peer 3 leaves ONLY parked image rows 1 and 2 idle:
    //    planner must NOT evict either image row, falling back to RAM-only plan.
    inner.set_active_scheduled_seqs(&[3]);
    let (idle_victims, state_victims, _) = inner.plan_state_room_victims(4, need).unwrap();
    assert!(
        idle_victims.is_empty(),
        "must never opportunistically evict parked image rows"
    );
    assert!(
        !state_victims.is_empty(),
        "must fall back to direct RAM-only plan when only image rows are idle"
    );

    let published_before = inner.prefix_states.counters.published;
    let _ = turn(&mut inner, 4, &prompt(60, 4));
    assert_eq!(inner.prefix_states.counters.refused_room, 0);
    assert_eq!(inner.prefix_states.counters.refused_live, 0);
    assert_eq!(inner.prefix_states.counters.published, published_before + 1);
    assert_eq!(inner.prefix_states.counters.dropped_memory, 1);
    assert!(
        inner.rows.contains_key(&1) && inner.rows.contains_key(&2),
        "both parked image rows must survive opportunistic state_room reclaim"
    );
    assert!(
        inner.media_specs.contains_key(&2),
        "parked media_specs for seq 2 must survive"
    );
    finish(&mut inner);

    // 3. Tighten `state_room` below `need` (`direct` is `None`) while only
    //    parked image rows 1 and 2 are idle: opportunistic reclaim must refuse
    //    with `RefusedRoom` rather than destroying a parked image row.
    inner.release_scheduled_cache(4).unwrap();
    inner.release_scheduled_recurrent_for(4);
    inner.activate_paged_seq(5).unwrap();
    let cur_room = inner.state_room();
    let sub_need_room = need - 1;
    assert!(cur_room >= sub_need_room);
    inner.memory_plan.dynamic_budget_bytes -= cur_room - sub_need_room;
    assert_eq!(inner.state_room(), sub_need_room);
    assert!(
        inner.projected_state_room_excluding(&[1]) >= need,
        "evicting row 1 would make room if it were not protected as an image row"
    );
    assert!(
        inner.plan_state_room_victims(5, need).is_none(),
        "must return None (RefusedRoom) instead of evicting parked image rows"
    );
    let refused_room_before = inner.prefix_states.counters.refused_room;
    let refused_live_before = inner.prefix_states.counters.refused_live;
    let _ = turn(&mut inner, 5, &prompt(60, 5));
    assert!(
        inner.prefix_states.counters.refused_room > refused_room_before,
        "must record refused_room when only parked image rows could free state_room"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_live,
        refused_live_before
    );
    assert!(
        inner.rows.contains_key(&1)
            && inner.rows.contains_key(&2)
            && inner.media_specs.contains_key(&2),
        "parked image rows must remain intact after RefusedRoom"
    );
    finish(&mut inner);

    // 4. Hard owner-capacity bound (`evict_excess_idle_rows`) remains unchanged
    //    and can still evict LRU idle row 1 when live rows exceed capacity.
    inner.activate_paged_seq(6).unwrap();
    assert!(
        inner.rows.len() + usize::from(inner.active_seq.is_some()) > inner.scheduler_capacity()
    );
    inner.evict_excess_idle_rows(6).unwrap();
    assert!(
        !inner.rows.contains_key(&1),
        "evict_excess_idle_rows must still enforce hard owner-capacity bounds on LRU idle rows"
    );
}

/// SSD restore preflight (`plan_room_for_state`) runs BEFORE `read_state()`
/// materializes the full staged `Cell` and BEFORE `commit_staged_disk_resume()`
/// evicts any planned RAM victims, so it MUST charge the full staged `need`
/// against live host headroom without crediting pending RAM evictions:
/// 1. Persist a valid prefix state `P1` to SSD and reopen so `P1` is disk-only
///    with an intact SSD chain.
/// 2. Publish a RAM prefix state `P2` occupying `ram_freed >= need` and tighten
///    `state_room` so `P2` is planned as the RAM victim: a RAM replacement
///    (`need - ram_freed == 0`) passes `tight_host` (`available = floor + need - 1`),
///    while the full staged `need` fails `tight_host`.
/// 3. Under `tight_host` + `scoped_ignore_other_apps_host_memory(false)`,
///    priming a turn matching `P1` refuses with `refused_live += 1`, never runs
///    `read_state()` (`disk_restored == 0`), does not evict `P2`, and keeps
///    `P1`'s SSD entry intact (`disk().is_some()`, `ram().is_none()`).
/// 4. Removing `tight_host` (normal headroom) and running the same prompt
///    restores `P1` cleanly from SSD (`disk_restored == 1`) matching cold logits.
#[test]
fn ssd_restore_preflight_charges_full_staged_cell_without_ram_credit_and_preserves_disk_entry() {
    use mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes;
    let _host = memory::scoped_fixture_host();
    let root = Root::new();

    // 1. Persist valid prefix state P1 (depth 96) to SSD and reopen disk-only.
    let p1_prompt = first_conversation(&root, &reuse_inner);
    assert_eq!(files(&root, "dflash2_state").len(), 1);
    let mut inner = on_disk(reuse_inner(), &root);
    assert_eq!(count(&inner.telemetry.adopted), 1);
    let p1_id = entry_at(&inner, 96).id();
    let p1_entry = inner.prefix_states.store.get(p1_id).unwrap();
    assert!(p1_entry.ram().is_none());
    assert!(p1_entry.disk().is_some());
    assert!(prefix_state::durable(p1_entry));
    assert!(
        disk(&inner).entry_ssd_intact(p1_entry),
        "P1 must be intact on SSD before restore preflight"
    );

    // 2. Publish a second RAM prefix state P2 (keep it RAM-only by deferring
    //    write-behind) and tighten `state_room` so `plan_state_room_victims`
    //    plans a RAM replacement with `ram_freed >= need`.
    disk_mut(&mut inner).delay = Duration::from_secs(3600);
    let p2_prompt = prompt(100, 2);
    let _ = turn(&mut inner, 1, &p2_prompt);
    finish(&mut inner);
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);
    assert!(inner.rows.is_empty());

    inner.activate_paged_seq(2).unwrap();
    let row = 96usize;
    let cell_bytes = memory::state_bytes(
        &inner.decoder.config,
        row as u64,
        GRID as u64,
        inner.has_mtp,
    );
    let need = cell_bytes + lineage_bytes(row, row / prefix_state::BLOCK_ROWS);
    let held_prefix = inner.prefix_states.bytes();
    let cur_room = inner.state_room();
    assert!(cur_room >= held_prefix);
    inner.memory_plan.dynamic_budget_bytes -= cur_room - held_prefix;
    assert_eq!(inner.state_room(), held_prefix);

    let (idle_victims, state_victims, ram_freed) = inner
        .plan_state_room_victims(2, need)
        .expect("state_room must fit by evicting P2's RAM state(s)");
    assert!(idle_victims.is_empty());
    assert!(!state_victims.is_empty());
    assert!(
        ram_freed >= need,
        "planned RAM victim eviction ({ram_freed}) must cover full staged `need` ({need})"
    );

    let base_host = memory::fixture_host();
    let floor = if inner.decoder.weights.plan.use_direct_turn_floor() {
        memory::DIRECT_TURN_FLOOR
    } else {
        memory::system_reserve(base_host.physical)
    };
    let tight_host = memory::HostMemory {
        free: floor + need - 1,
        file: 0,
        ..base_host
    };

    // 3. Under `tight_host` (`available = floor + need - 1`), priming a turn
    //    matching P1's prompt MUST fail `plan_room_for_state` with
    //    `refused_live += 1`, skip `read_state()` (`disk_restored == 0`), leave
    //    P2 un-evicted, and preserve P1's intact SSD entry.
    let followup = fork(&p1_prompt, 98, 110, 3);
    let refused_live_before = inner.prefix_states.counters.refused_live;
    let refused_room_before = inner.prefix_states.counters.refused_room;
    {
        let _ignore = memory::scoped_ignore_other_apps_host_memory(false);
        let _tight = memory::scoped_test_host(tight_host);
        mlx_core::array::clear_cache();
        assert!(
            !inner.state_fits_live_for_store(need, need, cell_bytes),
            "tight_host must reject full staged `need`"
        );
        assert!(
            inner.state_fits_live_for_store(0, 0, 0),
            "tight_host must accept zero-net RAM replacement (`need - ram_freed == 0`)"
        );
        let prefix = inner
            .prime_prefix_state(&followup, true, 32, &[], 0)
            .unwrap();
        assert_eq!(
            prefix.cached, 0,
            "tight_host must refuse SSD restore instead of crediting P2's pending eviction"
        );
    }
    assert_eq!(
        inner.prefix_states.counters.refused_live,
        refused_live_before + 1,
        "plan_room_for_state must record refused_live when full staged `need` exceeds tight_host"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_room, refused_room_before,
        "live refusal must not be miscounted as refused_room"
    );
    assert_eq!(
        count(&inner.telemetry.disk_restored),
        0,
        "SSD read_state() must never run when preflight refuses live headroom"
    );
    let p1_after_refusal = inner
        .prefix_states
        .store
        .get(p1_id)
        .expect("P1 entry must NOT be removed on live-memory preflight refusal");
    assert!(
        p1_after_refusal.ram().is_none(),
        "P1 must remain disk-only after live-memory preflight refusal"
    );
    assert!(
        p1_after_refusal.disk().is_some(),
        "P1 SSD entry must remain intact (`disk().is_some()`)"
    );
    assert!(
        disk(&inner).entry_ssd_intact(p1_after_refusal),
        "P1 SSD chain must remain intact after preflight refusal"
    );
    assert!(
        state_victims.iter().all(|&id| {
            inner
                .prefix_states
                .store
                .get(id)
                .is_some_and(|e| e.ram().is_some())
        }),
        "preflight refusal must not evict P2's RAM state(s)"
    );
    inner.release_scheduled_cache(2).unwrap();
    inner.release_scheduled_recurrent_for(2);

    // 4. Removing `tight_host` (back to normal fixture headroom) and running
    //    the same prompt restores P1 cleanly from SSD and matches cold logits.
    let (cached, logits) = turn(&mut inner, 3, &followup);
    assert_eq!(cached, row);
    assert_eq!(
        count(&inner.telemetry.disk_restored),
        1,
        "normal headroom must restore P1 cleanly from SSD"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_live,
        refused_live_before + 1,
        "restore under normal headroom must not record another live refusal"
    );
    let p1_restored = inner
        .prefix_states
        .store
        .get(p1_id)
        .expect("P1 must stay in store after SSD restore");
    assert!(p1_restored.ram().is_some());
    assert!(p1_restored.disk().is_some());
    assert_eq!(logits, cold_logits_on(reuse_inner(), &followup));
    finish(&mut inner);
}

/// Negative witness cache (`negative_intact_cache`): once a degraded SSD chain
/// misses and records its missing witness, subsequent `entry_ssd_intact` calls
/// hit in O(1) across both unrelated removals (epoch bumps) and inserts with
/// zero re-hashing, advance to a new witness if the first missing block is
/// re-persisted while another is still missing, and return `true` again once
/// every missing block is restored.
#[test]
fn entry_ssd_intact_negative_witness_hits_across_epochs_and_recovers_on_reinsert() {
    let _host = memory::scoped_fixture_host();
    let a = prompt(100, 1);
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);
    let (_, begun, _) = speculative_turn(&mut inner, &a);
    assert!(begun);
    finish(&mut inner);
    inner.release_scheduled_speculation(1);
    settle(&mut inner);

    let entry = entry_at(&inner, 96);
    let fp = disk(&inner).fingerprint();
    let blocks = entry.depth() / prefix_state::BLOCK_ROWS;
    let keys: Vec<Vec<u64>> = (0..blocks)
        .map(|i| entry.extra_keys().get(i).cloned().unwrap_or_default())
        .collect();
    let kv_keys = prefix_disk::chain(
        ColdGroup::Kv,
        fp,
        entry.tokens(),
        &keys,
        entry.salt(),
        blocks,
    );
    assert_eq!(kv_keys.len(), 3);

    let mgr = store(&inner);
    let saved_kv1 = mgr
        .load(kv_keys[1], fp)
        .expect("settled KV block 1 must load from cold cache");
    let saved_kv2 = mgr
        .load(kv_keys[2], fp)
        .expect("settled KV block 2 must load from cold cache");

    // 1. Warm positive intact cache.
    assert!(disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 1);
    assert_eq!(disk(&inner).intact_cache_hits(), 0);

    // 2. Evict KV block 1: first probe misses and caches witness (Kv, kv_keys[1]).
    assert!(mgr.remove(&kv_keys[1]));
    assert!(!disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 2);
    assert_eq!(disk(&inner).intact_cache_hits(), 0);

    // 3. Repeated probe hits the negative witness cache (zero SHA-256 re-hash).
    assert!(!disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 2);
    assert_eq!(disk(&inner).intact_cache_hits(), 1);

    // 4. Removing another block (advances removal_epoch) AND inserting an unrelated
    //    block must NOT invalidate the negative witness hit while kv_keys[1] is absent.
    let epoch_before = mgr.removal_epoch().unwrap();
    assert!(mgr.remove(&kv_keys[2]));
    assert!(mgr.removal_epoch().is_some_and(|e| e > epoch_before));
    let mut unrelated = saved_kv1.clone();
    unrelated.key =
        mlx_paged_attn::ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[99; 16], &[], 7, 0);
    assert!(mgr.enqueue(unrelated).unwrap());
    assert!(mgr.drain(Duration::from_secs(5)));

    assert!(!disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 2);
    assert_eq!(disk(&inner).intact_cache_hits(), 2);

    // 5. Re-inserting kv_keys[1] evicts the old witness and re-verifies:
    //    kv_keys[2] is still absent, so misses increments and kv_keys[2] becomes the new witness.
    assert!(mgr.enqueue(saved_kv1).unwrap());
    assert!(mgr.drain(Duration::from_secs(5)));
    assert!(!disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 3);
    assert_eq!(disk(&inner).intact_cache_hits(), 2);

    // Subsequent probe hits on the new witness (Kv, kv_keys[2]).
    assert!(!disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 3);
    assert_eq!(disk(&inner).intact_cache_hits(), 3);

    // 6. Re-inserting kv_keys[2] restores the full chain: next probe re-verifies
    //    and returns true, repopulating the positive intact cache.
    assert!(mgr.enqueue(saved_kv2).unwrap());
    assert!(mgr.drain(Duration::from_secs(5)));
    assert!(disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 4);
    assert_eq!(disk(&inner).intact_cache_hits(), 3);

    assert!(disk(&inner).entry_ssd_intact(entry));
    assert_eq!(disk(&inner).intact_cache_misses(), 4);
    assert_eq!(disk(&inner).intact_cache_hits(), 4);
}

/// Dedicated read staging buffer: an SSD state restore (`read_state`) must NOT
/// stall up to `SLOT_WAIT` (2 s) or fail with `Busy` while the background state
/// writer is holding the write lane's single `staging` buffer in flight.
#[test]
fn read_state_does_not_stall_behind_inflight_state_write() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (64, 0));
    disk_mut(&mut inner).delay = Duration::ZERO;

    // 1. Persist Turn 1's state at row 96 to SSD and demote it to disk-only.
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    settle(&mut inner);
    let first_id = entry_at(&inner, 96).id();
    assert!(prefix_state::durable(entry_at(&inner, 96)));
    assert_eq!(disk(&inner).encoded, 1);
    inner.prefix_states.release(first_id);
    let demoted = inner
        .prefix_states
        .store
        .get(first_id)
        .expect("durable state must remain disk-only after RAM release");
    assert!(demoted.ram().is_none() && demoted.disk().is_some());

    // 2. Stall the writer and trigger Turn 2's state write so it claims the
    //    write lane's `self.lane.staging` buffer in flight.
    let release = stall_writer(&inner);
    turn(&mut inner, 2, &prompt(100, 2));
    finish(&mut inner);
    assert_eq!(
        disk(&inner).encoded,
        2,
        "Turn 2 must claim the write staging buffer while the writer is stalled"
    );

    // 3. Follow-up on Turn 1's prefix must read from SSD via the dedicated read
    //    buffer immediately (far below SLOT_WAIT = 2 s) and match cold logits.
    let b = fork(&a, 98, 110, 3);
    let started = Instant::now();
    let (cached, logits) = turn(&mut inner, 3, &b);
    let elapsed = started.elapsed();
    assert_eq!(
        cached, 96,
        "SSD restore must succeed while a background state write holds staging"
    );
    assert_eq!(
        disk(&inner).overflow_read_allocs(),
        1,
        "overflow read staging must be used when need + extra_staging fits"
    );
    assert_eq!(count(&inner.telemetry.disk_restored), 1);
    assert!(
        elapsed < Duration::from_secs(1),
        "read_state stalled behind in-flight writer for {elapsed:?} (SLOT_WAIT is 2s)"
    );
    assert_eq!(logits, cold_logits_on(reuse_inner(), &b));

    release.send(()).unwrap();
    finish(&mut inner);
    settle(&mut inner);
}

/// While a background state write holds `lane.staging` in flight, `stage_resume_from_disk`
/// checks `need + extra_staging` against `state_room` and live host headroom without
/// recording a refusal; when overflow staging does not fit but retained `need` does,
/// it falls back to `overflow_budget = 0` so `read_state` never allocates an unbudgeted
/// second buffer and instead waits up to `slot_wait` for `lane.staging`:
/// - When the writer stays stalled past a short `slot_wait`, both tight `state_room`
///   and tight live host headroom return `Busy` cleanly with 0 overflow allocations,
///   preserving P1 intact on SSD and leaving P2 un-evicted.
/// - When the writer finishes within normal `slot_wait`, the exact same tight limits
///   reclaim `lane.staging` with 0 overflow allocations, restore P1 cleanly, and match
///   cold logits.
#[test]
fn ssd_restore_charges_overflow_read_staging_against_live_headroom_and_state_room() {
    use mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes;
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (64, 0));
    disk_mut(&mut inner).delay = Duration::ZERO;

    // 1. Persist Turn 1's state (depth 96) to SSD and demote it to disk-only.
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);
    settle(&mut inner);
    let p1_id = entry_at(&inner, 96).id();
    assert!(prefix_state::durable(entry_at(&inner, 96)));
    assert_eq!(disk(&inner).encoded, 1);
    let turn1_ids: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .map(|e| e.id())
        .collect();
    for id in turn1_ids {
        inner.prefix_states.release(id);
    }
    assert_eq!(
        inner.prefix_states.store.entries().count(),
        1,
        "only durable P1 should remain after releasing Turn 1 RAM entries"
    );
    let demoted = inner
        .prefix_states
        .store
        .get(p1_id)
        .expect("durable state must remain disk-only after RAM release");
    assert!(demoted.ram().is_none() && demoted.disk().is_some());

    // 2. Stall the writer and trigger Turn 2's state write so it claims
    //    `lane.staging` in flight. Release Turn 2's row so no parked idle row
    //    can inflate `projected_state_room_excluding`, and release any extra
    //    interior checkpoints from Turn 2 so only P1 (disk-only) and P2 (RAM,
    //    write in-flight) occupy the store.
    let release = stall_writer(&inner);
    turn(&mut inner, 2, &prompt(100, 2));
    finish(&mut inner);
    inner.release_scheduled_cache(2).unwrap();
    inner.release_scheduled_recurrent_for(2);
    assert!(inner.rows.is_empty());
    assert_eq!(
        disk(&inner).encoded,
        2,
        "Turn 2 must claim the write staging buffer while the writer is stalled"
    );
    let p2_id = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.id() != p1_id && e.depth() == 96)
        .expect("Turn 2 must publish a RAM prefix state at row 96")
        .id();
    let extra_turn2_ids: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .map(|e| e.id())
        .filter(|&id| id != p1_id && id != p2_id)
        .collect();
    for id in extra_turn2_ids {
        inner.prefix_states.release(id);
    }
    assert_eq!(inner.prefix_states.store.entries().count(), 2);

    let row = 96usize;
    let cell_bytes = memory::state_bytes(
        &inner.decoder.config,
        row as u64,
        GRID as u64,
        inner.has_mtp,
    );
    let need = cell_bytes + lineage_bytes(row, row / prefix_state::BLOCK_ROWS);
    let extra_staging: u64 = disk(&inner).spans().iter().sum();
    assert!(extra_staging > 0, "lane staging span must be non-zero");
    let live_need = need + extra_staging;
    let b = fork(&a, 98, 110, 3);

    // Shorten `slot_wait` so the stalled-writer `Busy` path stays fast.
    disk(&inner).set_slot_wait(Duration::from_millis(25));

    // 3a. Tighten `state_room` so retained `need` fits alongside pinned in-flight
    //     P2 (`!copy.landed` is non-evictable), but `need + extra_staging` does NOT.
    //     Preflight falls back to `overflow_budget = 0`: 0 overflow allocations,
    //     `Busy` after `slot_wait`, P1 SSD intact, P2 NOT evicted.
    let saved_budget = inner.memory_plan.dynamic_budget_bytes;
    let room_for_need = inner.prefix_states.bytes() + need;
    assert!(
        inner.prefix_states.room_for(room_for_need, need).is_some(),
        "room_for_need must fit retained `need`"
    );
    assert!(
        inner
            .prefix_states
            .room_for(room_for_need, live_need)
            .is_none(),
        "room_for_need must reject `need + extra_staging`"
    );
    inner.activate_paged_seq(3).unwrap();
    let cur_room = inner.state_room();
    assert!(cur_room >= room_for_need);
    inner.memory_plan.dynamic_budget_bytes -= cur_room - room_for_need;
    assert_eq!(inner.state_room(), room_for_need);

    let refused_room_before = inner.prefix_states.counters.refused_room;
    let refused_live_before = inner.prefix_states.counters.refused_live;
    let prefix_room_busy = inner.prime_prefix_state(&b, true, 32, &[], 0).unwrap();
    assert_eq!(
        prefix_room_busy.cached, 0,
        "tight state_room with stalled writer must return Busy after slot_wait"
    );
    assert_eq!(
        disk(&inner).overflow_read_allocs(),
        0,
        "tight state_room fallback must pass overflow_budget = 0 (0 overflow allocations)"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_room, refused_room_before,
        "zero-budget fallback must not record refused_room when retained `need` fits"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_live, refused_live_before,
        "zero-budget fallback must not record refused_live"
    );
    assert_eq!(count(&inner.telemetry.disk_restored), 0);
    let p1_after_room = inner
        .prefix_states
        .store
        .get(p1_id)
        .expect("P1 must stay in store after Busy");
    assert!(p1_after_room.ram().is_none() && p1_after_room.disk().is_some());
    assert!(disk(&inner).entry_ssd_intact(p1_after_room));
    assert!(
        inner
            .prefix_states
            .store
            .get(p2_id)
            .is_some_and(|e| e.ram().is_some()),
        "Busy must not evict P2"
    );

    inner.memory_plan.dynamic_budget_bytes = saved_budget;
    inner.release_scheduled_cache(3).unwrap();
    inner.release_scheduled_recurrent_for(3);

    // 3b. Restore full `state_room`, then tighten live host headroom to
    //     `floor + need` so `need` fits, but `need + extra_staging` does NOT.
    //     Preflight again falls back to `overflow_budget = 0`: 0 overflow
    //     allocations, `Busy` after `slot_wait`, P1 SSD intact, P2 NOT evicted.
    let base_host = memory::fixture_host();
    let floor = if inner.decoder.weights.plan.use_direct_turn_floor() {
        memory::DIRECT_TURN_FLOOR
    } else {
        memory::system_reserve(base_host.physical)
    };
    let tight_host = memory::HostMemory {
        free: floor + need,
        file: 0,
        ..base_host
    };
    inner.activate_paged_seq(4).unwrap();
    let refused_room_after_3a = inner.prefix_states.counters.refused_room;
    let refused_live_after_3a = inner.prefix_states.counters.refused_live;
    {
        let _ignore = memory::scoped_ignore_other_apps_host_memory(false);
        let _tight = memory::scoped_test_host(tight_host);
        mlx_core::array::clear_cache();
        assert!(
            inner.state_fits_live_for_store(need, need, cell_bytes),
            "tight_host must accept retained `need` alone"
        );
        assert!(
            !inner.state_fits_live_for_store(live_need, live_need, cell_bytes),
            "tight_host must reject `need + extra_staging`"
        );
        let prefix_live_busy = inner.prime_prefix_state(&b, true, 32, &[], 0).unwrap();
        assert_eq!(
            prefix_live_busy.cached, 0,
            "tight_host with stalled writer must return Busy after slot_wait"
        );
    }
    assert_eq!(
        disk(&inner).overflow_read_allocs(),
        0,
        "tight_host fallback must pass overflow_budget = 0 (0 overflow allocations)"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_live, refused_live_after_3a,
        "zero-budget fallback must not record refused_live when retained `need` fits"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_room, refused_room_after_3a,
        "zero-budget fallback must not record refused_room"
    );
    assert_eq!(count(&inner.telemetry.disk_restored), 0);
    let p1_after_live = inner
        .prefix_states
        .store
        .get(p1_id)
        .expect("P1 must stay in store after Busy");
    assert!(p1_after_live.ram().is_none() && p1_after_live.disk().is_some());
    assert!(disk(&inner).entry_ssd_intact(p1_after_live));
    assert!(
        inner
            .prefix_states
            .store
            .get(p2_id)
            .is_some_and(|e| e.ram().is_some()),
        "Busy must not evict P2"
    );
    inner.release_scheduled_cache(4).unwrap();
    inner.release_scheduled_recurrent_for(4);

    // 4. Restore normal `slot_wait` (2 s) and keep BOTH tight `state_room`
    //    (`room_for_need`) AND tight live host headroom (`tight_host`) while
    //    the writer is STILL stalled, releasing it from a background thread
    //    after ~50 ms. `read_state` waits with `overflow_budget = 0`, reclaims
    //    `lane.staging` with 0 overflow allocations, restores P1, and matches
    //    cold logits.
    disk(&inner).set_slot_wait(Duration::from_secs(2));
    inner.activate_paged_seq(5).unwrap();
    let cur_room = inner.state_room();
    assert!(cur_room >= room_for_need);
    inner.memory_plan.dynamic_budget_bytes -= cur_room - room_for_need;
    assert_eq!(inner.state_room(), room_for_need);

    let refused_room_before_restore = inner.prefix_states.counters.refused_room;
    let refused_live_before_restore = inner.prefix_states.counters.refused_live;
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        let _ = release.send(());
    });
    let prefix = {
        let _ignore = memory::scoped_ignore_other_apps_host_memory(false);
        let _tight = memory::scoped_test_host(tight_host);
        mlx_core::array::clear_cache();
        inner.prime_prefix_state(&b, true, 32, &[], 0).unwrap()
    };
    releaser.join().unwrap();
    inner.memory_plan.dynamic_budget_bytes = saved_budget;

    let cached = mlx_core::engine::backend::PagedPrefix::effective_cached_prefix_len(&prefix);
    assert_eq!(
        cached, row,
        "SSD restore must succeed via lane.staging when writer finishes within slot_wait under tight limits"
    );
    assert_eq!(
        disk(&inner).overflow_read_allocs(),
        0,
        "reclaiming lane.staging under zero-budget fallback must perform 0 overflow allocations"
    );
    assert_eq!(count(&inner.telemetry.disk_restored), 1);
    assert_eq!(
        inner.prefix_states.counters.refused_room,
        refused_room_before_restore
    );
    assert_eq!(
        inner.prefix_states.counters.refused_live,
        refused_live_before_restore
    );
    let logits = inner
        .paged_prefill(&b[cached..], &prefix, super::prefix_reuse::gpu())
        .unwrap();
    assert_eq!(f32s(&logits), cold_logits_on(reuse_inner(), &b));
    finish(&mut inner);
    settle(&mut inner);
}

/// On CUDA, MLX's reusable allocator cache (`cache_memory_bytes()`) can credit
/// GPU `Cell` allocations, but must NEVER authorize a host-only overflow
/// `Vec<u8>` read-staging buffer when raw host availability would cross
/// `state_live_floor`. When raw host availability cannot cover `extra_staging`
/// above `floor` even with a populated CUDA allocator cache, `stage_resume_from_disk`
/// must fall back to `overflow_budget = 0` (0 overflow allocations) and wait on
/// `lane.staging`.
#[test]
fn cuda_cache_credit_does_not_authorize_host_only_overflow_staging() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes;
    if !mlx_core::accelerator::cuda_ops_available() || mlx_core::accelerator::host_has_metal() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk_with(reuse_inner(), &root, "fixture", (64, 0));
    disk_mut(&mut inner).delay = Duration::ZERO;

    // 1. Persist Turn 1's state (depth 96) to SSD and demote it to disk-only.
    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    finish(&mut inner);
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);
    settle(&mut inner);
    let p1_id = entry_at(&inner, 96).id();
    assert!(prefix_state::durable(entry_at(&inner, 96)));
    let turn1_ids: Vec<_> = inner
        .prefix_states
        .store
        .entries()
        .map(|e| e.id())
        .collect();
    for id in turn1_ids {
        inner.prefix_states.release(id);
    }
    assert!(
        inner
            .prefix_states
            .store
            .get(p1_id)
            .is_some_and(|e| e.ram().is_none() && e.disk().is_some())
    );

    // 2. Stall the writer and trigger Turn 2's state write so `lane.staging` is
    //    held in flight.
    let release = stall_writer(&inner);
    turn(&mut inner, 2, &prompt(100, 2));
    finish(&mut inner);
    inner.release_scheduled_cache(2).unwrap();
    inner.release_scheduled_recurrent_for(2);
    assert_eq!(disk(&inner).encoded, 2);

    let row = 96usize;
    let cell_bytes = memory::state_bytes(
        &inner.decoder.config,
        row as u64,
        GRID as u64,
        inner.has_mtp,
    );
    let need = cell_bytes + lineage_bytes(row, row / prefix_state::BLOCK_ROWS);
    let extra_staging: u64 = disk(&inner).spans().iter().sum();
    assert!(extra_staging > 0, "lane staging span must be non-zero");
    let live_need = need + extra_staging;
    let b = fork(&a, 98, 110, 3);

    // 3. Seed MLX's CUDA allocator cache with a dropped 32 MiB device buffer so
    //    `cache_memory_bytes()` easily exceeds `extra_staging + need + 1 MiB`.
    {
        let scratch = MxArray::zeros(&[8 * 1024 * 1024], Some(DType::Float32)).unwrap();
        scratch.eval();
    }
    let seeded_cache = mlx_core::array::memory::cache_memory_bytes();
    assert!(
        seeded_cache > extra_staging + need + (1 << 20),
        "expected seeded CUDA allocator cache ({seeded_cache}) > extra_staging + need + 1 MiB"
    );

    let base_host = memory::fixture_host();
    let floor = if inner.decoder.weights.plan.use_direct_turn_floor() {
        memory::DIRECT_TURN_FLOOR
    } else {
        memory::system_reserve(base_host.physical)
    };
    let host_with_free = |free: u64| memory::HostMemory {
        free,
        file: 0,
        ..base_host
    };

    // 4. Direct gate checks with populated CUDA `cache_bytes`:
    //    - At CUDA_LIVE_MIN_FREE (1 GiB, below `floor`): host-only extra must fail.
    //    - At `floor - 1 MiB`: retained `need` alone passes via CUDA cache credit,
    //      but host-only `extra_staging` must fail.
    //    - At `floor + extra_staging - 1`: still 1 byte below `floor` after
    //      deducting `extra_staging`, so must fail.
    //    - At `floor + extra_staging`: raw host covers `extra_staging` without
    //      crossing `floor` and CUDA cache covers `need`, so passes.
    {
        let _ignore = memory::scoped_ignore_other_apps_host_memory(false);
        {
            let _h = memory::scoped_test_host(host_with_free(1 << 30));
            assert!(
                !inner.state_fits_live_for_store_with_host_extra(
                    live_need,
                    need,
                    cell_bytes,
                    extra_staging,
                ),
                "host-only extra_staging at 1 GiB must not borrow CUDA cache credit"
            );
        }
        {
            let _h = memory::scoped_test_host(host_with_free(floor - (1 << 20)));
            assert!(
                inner.state_fits_live_for_store_with_host_extra(need, need, cell_bytes, 0),
                "retained GPU need alone should credit seeded CUDA cache above 1 GiB"
            );
            assert!(
                !inner.state_fits_live_for_store_with_host_extra(
                    live_need,
                    need,
                    cell_bytes,
                    extra_staging,
                ),
                "host-only extra_staging below floor must be rejected even with seeded CUDA cache"
            );
        }
        {
            let _h = memory::scoped_test_host(host_with_free(floor + extra_staging - 1));
            assert!(
                !inner.state_fits_live_for_store_with_host_extra(
                    live_need,
                    need,
                    cell_bytes,
                    extra_staging,
                ),
                "1 byte below floor after deducting extra_staging must be rejected"
            );
        }
        {
            let _h = memory::scoped_test_host(host_with_free(floor + extra_staging));
            assert!(
                inner.state_fits_live_for_store_with_host_extra(
                    live_need,
                    need,
                    cell_bytes,
                    extra_staging,
                ),
                "raw host covering extra_staging above floor + CUDA cache covering need must pass"
            );
        }
    }

    // 5. End-to-end `stage_resume_from_disk` at `floor - 1 MiB` with populated
    //    CUDA cache and stalled writer: must NOT allocate an overflow `Vec<u8>`,
    //    falling back to `overflow_budget = 0` and returning `Busy` after `slot_wait`.
    disk(&inner).set_slot_wait(Duration::from_millis(25));
    inner.activate_paged_seq(3).unwrap();
    let refused_live_before = inner.prefix_states.counters.refused_live;
    {
        let _ignore = memory::scoped_ignore_other_apps_host_memory(false);
        let _h = memory::scoped_test_host(host_with_free(floor - (1 << 20)));
        let prefix = inner.prime_prefix_state(&b, true, 32, &[], 0).unwrap();
        assert_eq!(
            prefix.cached, 0,
            "zero-budget fallback with stalled writer must return Busy after slot_wait"
        );
    }
    assert_eq!(
        disk(&inner).overflow_read_allocs(),
        0,
        "seeded CUDA cache must never authorize an overflow Vec<u8> allocation"
    );
    assert_eq!(
        inner.prefix_states.counters.refused_live, refused_live_before,
        "zero-budget fallback must not record refused_live when retained need passes"
    );
    inner.release_scheduled_cache(3).unwrap();
    inner.release_scheduled_recurrent_for(3);

    // 6. Release the stalled writer while waiting under the same tight host +
    //    seeded CUDA cache: restores P1 via `lane.staging` with 0 overflow allocs.
    disk(&inner).set_slot_wait(Duration::from_secs(2));
    inner.activate_paged_seq(4).unwrap();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        let _ = release.send(());
    });
    let prefix = {
        let _ignore = memory::scoped_ignore_other_apps_host_memory(false);
        let _h = memory::scoped_test_host(host_with_free(floor - (1 << 20)));
        inner.prime_prefix_state(&b, true, 32, &[], 0).unwrap()
    };
    releaser.join().unwrap();
    assert_eq!(
        mlx_core::engine::backend::PagedPrefix::effective_cached_prefix_len(&prefix),
        row,
        "zero-budget wait must reclaim lane.staging and restore P1"
    );
    assert_eq!(
        disk(&inner).overflow_read_allocs(),
        0,
        "reclaiming lane.staging must perform 0 overflow allocations"
    );
    assert_eq!(count(&inner.telemetry.disk_restored), 1);

    finish(&mut inner);
    settle(&mut inner);
}

/// A temporary (`--no-persist-cache`, `persistent = false`) disk tier with no
/// memory pressure writes nothing to SSD and must clear idle demotion on the
/// first idle tick instead of re-arming `wake_at` every 250 ms forever.
#[test]
fn temporary_tier_without_demand_does_not_rearm_idle_wake() {
    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = reuse_inner();
    open_tier_once(&mut inner, &root.switch_off(), Some("fixture"), (8, 0));
    assert!(!disk(&inner).tier().persistent);
    let (woke, wakes) = std::sync::mpsc::channel::<()>();
    disk(&inner)
        .closer()
        .upgrade()
        .unwrap()
        .set_wake(Arc::new(move || {
            let _ = woke.send(());
        }));

    let a = prompt(100, 1);
    turn(&mut inner, 1, &a);
    inner.finalize_paged_turn(false, 0);
    inner.save_paged_history(&[], &[], false, true).unwrap();
    assert!(entry_at(&inner, 96).ram().is_some());
    assert!(entry_at(&inner, 96).disk().is_none());

    inner.prefix_states.idle_demote_delay_override = Some(Duration::ZERO);
    inner.set_turn_cancel_flag(None);
    tick(&mut inner);

    // Drain any initial wake armed by `set_turn_cancel_flag(None)` before
    // checking that idle demotion cleared `wake_at` and does not re-arm it.
    std::thread::sleep(Duration::from_millis(20));
    while wakes.try_recv().is_ok() {}
    let epoch_after = disk(&inner).plan_epoch();

    std::thread::sleep(Duration::from_millis(10));
    tick(&mut inner);
    assert_eq!(
        disk(&inner).plan_epoch(),
        epoch_after,
        "temporary tier without demand must not re-arm wake_at on subsequent idle ticks"
    );
    assert!(
        wakes.recv_timeout(Duration::from_millis(350)).is_err(),
        "temporary tier without demand must not keep firing 250ms idle wakes"
    );
    assert!(
        entry_at(&inner, 96).ram().is_some(),
        "temporary tier without SSD copy must keep the RAM state intact"
    );
    assert!(root.temp_objects(".safetensors").is_empty());
}

/// While a sibling turn remains open in `open_turns`, closing seq 1 on a
/// `StorageModeShared` pool whose `max_pinned_blocks` is smaller than seq 1's
/// block count pins only the first batch in `step_now` (marking
/// `synced_after_close = true`) and drains all remaining blocks via
/// `poll_disk_landings()` with ZERO GPU sync (`PoolBlocks::begin`) calls.
#[test]
fn closed_cursor_drains_via_poll_disk_landings_with_zero_gpu_sync_while_sibling_open() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use mlx_core::models::qwen4_exp::paged;

    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = reuse_inner();
    let cfg = inner.decoder.config.clone();
    // 16-block pool -> `max_pinned_blocks = (16 / 4).max(1) = 4`.
    inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 16, 16).unwrap());
    inner.decoder.adopt_plan(256, 256);
    if !inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .layer_kv_pool()
        .is_all_shared()
    {
        return;
    }
    let mut inner = on_disk(inner, &root);
    assert_eq!(
        disk(&inner).delay,
        prefix_disk::DELAY,
        "keep full 10s DELAY so multi-subagent expedite is exercised"
    );

    // Open sibling seq 2 and keep it in `open_turns` throughout.
    inner.scheduled_turn_opened(2);
    inner.scheduled_turn_opened(1);
    // 200 tokens -> 6 full 32-token blocks (> max_pinned_blocks = 4).
    let a = prompt(200, 31);
    turn(&mut inner, 1, &a);
    let entry_id = entry_at(&inner, 192).id();

    // Hold parker during turn close so `step_now` pins batch 1 (4 blocks) and
    // leaves blocks 4..6 on the closed synced cursor.
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);
    inner.save_paged_history(&[], &[], false, true).unwrap();
    assert!(inner.open_turns.contains(&2));
    assert!(
        disk(&inner).encoded >= 1,
        "closing seq 1 while sibling seq 2 is open must expedite seq 1 past DELAY"
    );

    // Inject a fault on `prefix_disk_pool_blocks_begin`: any GPU sync inside
    // `poll_disk_landings` would immediately abort pinning and prevent the
    // remaining blocks 4..6 from landing on SSD.
    let step_runs_before = disk(&inner).step_runs;
    let _no_gpu_sync = mlx_core::array::fail_native_call_at(
        "prefix_disk_pool_blocks_begin",
        "poll_disk_landings must not call PoolBlocks::begin",
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut intact = false;
    while Instant::now() < deadline {
        inner.poll_disk_landings();
        if let Some(entry) = inner.prefix_states.store.get(entry_id)
            && inner.entry_durable_intact(entry)
        {
            intact = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        disk(&inner).step_runs,
        step_runs_before,
        "poll_disk_landings must not invoke PrefixDisk::pass / top_up_all"
    );
    assert!(
        intact,
        "seq 1's 6-block prefix must become SSD-intact via poll_disk_landings with ZERO PoolBlocks::begin GPU syncs while seq 2 stays open"
    );
    assert!(inner.open_turns.contains(&2));
}

/// While sibling `seq 2` stays open in `open_turns`, per-owner idle demotion
/// unpins closed idle `seq 1` (releasing its `BlockTable`, `rows[1]`, and
/// durable RAM `prefix_states`, and evicting its `ref_count == 1` cached KV
/// blocks back to `free_blocks`) while keeping `seq 2`'s live `BlockTable` and
/// blocks completely untouched.
#[test]
fn per_owner_idle_demotion_unpins_idle_owner_and_frees_blocks_while_sibling_open() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;

    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = on_disk(reuse_inner(), &root);

    // Subagent 1 runs and closes cleanly.
    inner.scheduled_turn_opened(1);
    let a = prompt(100, 17);
    turn(&mut inner, 1, &a);
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);
    inner.save_paged_history(&[], &[], false, true).unwrap();

    // Subagent 2 opens and stays active in `open_turns` with distinct prompt B.
    inner.scheduled_turn_opened(2);
    let b = prompt(100, 53);
    turn(&mut inner, 2, &b);
    assert!(inner.open_turns.contains(&2));
    assert!(!inner.open_turns.contains(&1));

    // Settle seq 1's SSD copy while seq 2 remains open.
    let seq1_id = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 96 && e.tokens() == &a[..96])
        .expect("seq 1 replay entry")
        .id();
    let seq2_id = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 96 && e.tokens() == &b[..96])
        .expect("seq 2 replay entry")
        .id();
    let seq1_chain = inner
        .prefix_states
        .store
        .get(seq1_id)
        .unwrap()
        .chain()
        .to_vec();
    let seq2_chain = inner
        .prefix_states
        .store
        .get(seq2_id)
        .unwrap()
        .chain()
        .to_vec();
    settle(&mut inner);
    assert!(
        inner.entry_durable_intact(inner.prefix_states.store.get(seq1_id).unwrap()),
        "seq 1 prefix must be SSD-intact before per-owner demotion"
    );

    // Before the 10s per-owner idle delay elapses, `tick` must NOT demote seq 1.
    tick(&mut inner);
    assert!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "seq 1 must stay live before PER_OWNER_IDLE_DEMOTE_DELAY elapses"
    );
    assert!(
        inner
            .prefix_states
            .store
            .get(seq1_id)
            .unwrap()
            .ram()
            .is_some(),
        "seq 1 RAM cell must stay resident before per-owner delay elapses"
    );

    let free_before = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap()
        .free_blocks;

    // Now expire the per-owner idle delay while seq 2 is STILL open in `open_turns`.
    inner.prefix_states.per_owner_idle_demote_delay_override = Some(Duration::ZERO);
    tick(&mut inner);

    let adapter = inner.decoder.paged.as_ref().unwrap();
    assert!(
        adapter.block_table_for(1).is_none(),
        "per-owner idle demotion must release idle seq 1's BlockTable"
    );
    assert!(
        !inner.rows.contains_key(&1) && inner.active_seq != Some(1),
        "per-owner idle demotion must drop idle seq 1's recurrent DecoderState"
    );
    assert!(
        inner
            .prefix_states
            .store
            .get(seq1_id)
            .unwrap()
            .ram()
            .is_none(),
        "per-owner idle demotion must drop seq 1's durable RAM cell"
    );
    assert!(
        inner.entry_durable_intact(inner.prefix_states.store.get(seq1_id).unwrap()),
        "seq 1 must remain SSD-intact as a disk-only entry"
    );
    assert!(
        seq1_chain.iter().all(|&h| !adapter.prefix_cached(h)),
        "seq 1's unique cached KV blocks must be evicted back to free_blocks"
    );
    let free_after = adapter.block_telemetry().unwrap().free_blocks;
    assert!(
        free_after > free_before,
        "evicting seq 1's blocks must increase free_blocks ({free_before} -> {free_after})"
    );

    // Active sibling seq 2 must be completely untouched.
    assert!(adapter.block_table_for(2).is_some());
    assert_eq!(inner.active_seq, Some(2));
    assert!(
        seq2_chain.iter().all(|&h| adapter.prefix_cached(h)),
        "active sibling seq 2's KV blocks must remain cached and pinned"
    );
    assert!(
        inner
            .prefix_states
            .store
            .get(seq2_id)
            .unwrap()
            .ram()
            .is_some(),
        "active sibling seq 2's in-use RAM entry must stay resident"
    );

    // Close seq 2, then verify seq 1's conversation restores cleanly from SSD.
    inner.scheduled_turn_closed(2);
    inner.finalize_paged_turn(true, 0);
    let a_follow = fork(&a, 98, 110, 77);
    let (cached, logits) = turn(&mut inner, 1, &a_follow);
    assert_eq!(cached, 96);
    assert_eq!(count(&inner.telemetry.disk_restored), 1);
    assert_eq!(logits, cold_logits_on(reuse_inner(), &a_follow));
    finish(&mut inner);
}

/// `preempt_scheduled_cache_with_prompt` preserves mid-prefill rolling
/// checkpoints (`depth >= MINIMUM_ROWS = 2048`), promotes `Checkpoint ->
/// Ordinary`, and expedites them to SSD before releasing `BlockTable`.
#[test]
fn preempt_scheduled_cache_with_prompt_preserves_mid_prefill_checkpoint_and_expedites_to_ssd() {
    use mlx_core::disk_tier::prefix_disk::MINIMUM_ROWS;
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
    use mlx_core::engine::scheduler::PreemptionMode;
    use mlx_core::models::qwen3_5::dflash2_state::store::{Lineage, StateClass};
    use mlx_core::models::qwen4_exp::paged;

    let _host = memory::scoped_fixture_host();
    let root = Root::new();
    let mut inner = reuse_inner();
    inner.has_mtp = false;
    let cfg = inner.decoder.config.clone();
    inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 96, 96).unwrap());
    let mut inner = on_disk(inner, &root);
    assert_eq!(disk(&inner).delay, prefix_disk::DELAY);
    disk_mut(&mut inner).minimum = MINIMUM_ROWS;

    // Capture a valid tiny Cell from a short prefill, then wire a synthetic
    // mid-prefill Turn for seq 1 with a Checkpoint at depth = MINIMUM_ROWS (2048)
    // and no replay point yet.
    let seed_prompt = prompt(64, 9);
    turn(&mut inner, 99, &seed_prompt);
    let base_cell = inner.decoder.cell(GRID).unwrap().unwrap();
    finish(&mut inner);
    inner.release_scheduled_cache(99).unwrap();
    inner.release_scheduled_recurrent_for(99);

    let depth = MINIMUM_ROWS; // 2048
    let blocks = depth / prefix_state::BLOCK_ROWS;
    let tokens: Vec<u32> = (0..depth + 64)
        .map(|i| 3 + ((i * 11 + 7) % 59) as u32)
        .collect();
    let keys: Vec<Vec<u64>> = vec![Vec::new(); blocks];
    let chain = inner.prefix_states.store.compute_chain(Lineage {
        tokens: &tokens[..depth],
        extra_keys: &keys,
        salt: 0,
    });
    assert_eq!(chain.len(), blocks);

    inner.scheduled_turn_opened(1);
    {
        let adapter = inner.decoder.paged.as_mut().unwrap();
        adapter.begin_request(1).unwrap();
        adapter.reserve_rows((depth + 32) as u32).unwrap();
        adapter.record_tokens(&tokens[..depth]).unwrap();
        assert!(
            adapter
                .register_committed_blocks_with_chain(depth, &keys, 0, &chain)
                .unwrap()
                .is_registered()
        );
    }
    let cp_id = inner
        .prefix_states
        .store
        .insert(
            Lineage {
                tokens: &tokens[..depth],
                extra_keys: &keys,
                salt: 0,
            },
            base_cell,
            StateClass::Checkpoint,
        )
        .unwrap()
        .id;
    assert!(inner.prefix_states.store.get(cp_id).unwrap().checkpoint());
    inner.prefix_states.turns.insert(
        1,
        prefix_state::Turn {
            salt: 0,
            prompt_len: tokens.len(),
            publish: true,
            is_media: false,
            resume: 0,
            last_end: depth,
            ends: vec![depth, tokens.len()],
            lineage: tokens[..depth].to_vec(),
            chain: chain.clone(),
            keys: keys.clone(),
            points: vec![prefix_state::Point {
                row: depth,
                checkpoint: true,
                head: false,
            }],
            dynamic_points: std::collections::HashSet::new(),
            cursor: 1,
            reached_replay: false,
            canonical: true,
            uses: Vec::new(),
            checkpoint: Some(cp_id),
            replay: None,
            single_pass_ckpt: false,
        },
    );
    disk_mut(&mut inner).start(1, &tokens[..depth], &keys, &chain, 0, GRID);

    let started = Instant::now();
    inner
        .preempt_scheduled_cache_with_prompt(1, tokens.len() as u32, 0, PreemptionMode::Recompute)
        .unwrap();

    // Mid-prefill checkpoint must be promoted from Checkpoint -> Ordinary,
    // expedited past DELAY = 10s, and seq 1's BlockTable must be released.
    assert!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "preemption must release victim seq 1's BlockTable"
    );
    assert!(
        !inner.prefix_states.store.get(cp_id).unwrap().checkpoint(),
        "mid-prefill checkpoint >= 2048 must be promoted to Ordinary on preemption"
    );
    assert!(
        disk(&inner).encoded >= 1,
        "promoted mid-prefill checkpoint must be expedited onto SSD immediately on preemption"
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut intact = false;
    while Instant::now() < deadline {
        inner.step_disk_now();
        if let Some(entry) = inner.prefix_states.store.get(cp_id)
            && inner.entry_durable_intact(entry)
        {
            intact = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        intact,
        "promoted mid-prefill checkpoint must land intact on SSD"
    );
    assert!(started.elapsed() < prefix_disk::DELAY);
}
