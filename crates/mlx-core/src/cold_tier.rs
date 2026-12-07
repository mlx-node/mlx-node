//! Process-global registry for the SSD cold tier
//! (`mlx_paged_attn::ColdCacheManager`) plus its NAPI stats surface.
//!
//! The tier is opened lazily on first use and is fail-open: if the root
//! cannot be opened (no HOME, unwritable disk, ...) inference proceeds
//! without persistence and `coldCacheStats()` reports `enabled: false`.

use std::collections::HashMap;
use std::fs;
use std::fs::File;
#[cfg(not(unix))]
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use mlx_paged_attn::{
    ColdCacheFingerprint, ColdCacheManager, ColdCacheStats, ColdSidecar, ColdSidecarLayout,
};
use napi_derive::napi;
use sha2::{Digest, Sha256};

use crate::array::memory::WeightsResident;
use crate::utils::gguf_source::GgufIdentity;

static GLOBAL: OnceLock<Option<Arc<ColdCacheManager>>> = OnceLock::new();

/// Per-turn capture budget, resolved once. See [`cold_capture_budget`].
static BUDGET: OnceLock<(usize, std::time::Duration)> = OnceLock::new();

/// Root that [`install_cold_cache_root`] opened the tier at, so a repeat call
/// with the same directory can be told apart from a conflicting one. Set only
/// by that function, and only after its `GLOBAL.set` succeeded.
static INSTALLED_ROOT: OnceLock<PathBuf> = OnceLock::new();

/// Overrides the cold-tier parent directory (primarily for tests). Read
/// once on first `global_cold_cache()` call; an empty value means the
/// default root (`~/.cache/mlx-node/paged/v1`).
const COLD_CACHE_DIR_ENV: &str = "MLX_COLD_CACHE_DIR";

/// Child of `MLX_COLD_CACHE_DIR` the tier actually operates in. Opening a
/// root chmods it 0700 and deletes leftover writer temp files, so those
/// behaviors must only ever touch a directory the cache created itself,
/// never the user-supplied directory verbatim.
const MANAGED_SUBDIR: &str = "mlx-paged-v1";

/// How many blocks one turn's cold-tier capture walk may add to the persisted
/// chain, and how long that walk may take. Both read once, on first use.
const CAPTURE_BLOCKS_ENV: &str = "MLX_COLD_CAPTURE_BLOCKS_PER_TURN";
const CAPTURE_BUDGET_MS_ENV: &str = "MLX_COLD_CAPTURE_BUDGET_MS";

/// Default per-turn capture depth, in blocks.
///
/// The walk used to have no policy at all: it stopped at the first block the
/// bounded writer queue refused, which made the per-turn rate an emergent
/// function of the filesystem — `(Q + 1) / (1 - Tc/Tw)`, ~12 blocks on this
/// machine, 9 under `F_FULLFSYNC`, and UNBOUNDED on a RAM disk. At ~12 blocks
/// (192 tokens) an 8 K-token prompt needed ~40 turns to persist, which is why
/// the restored prefix measured 1.4-6.2% of the prompt.
///
/// 128 blocks is chosen so a typical agent prompt is fully covered within a few
/// turns while the tail stays inside the deadline below at the measured `Tw`
/// (~0.43-1.27 ms/object): 128 x 1.27 ms = 163 ms worst case, 55 ms typical.
const DEFAULT_CAPTURE_BLOCKS_PER_TURN: usize = 128;

/// Wall-clock ceiling on one capture walk. Bounds the turn tail even when the
/// storage device stalls, and is what makes the walk safe on a filesystem fast
/// enough that the queue never refuses (where the old walk covered the whole
/// prompt in one turn: ~0.9 s of tail at 64 K tokens).
const DEFAULT_CAPTURE_BUDGET_MS: u64 = 250;

/// Per-turn budget for `ColdTierWalk::capture_chain`, read once from the
/// environment.
///
/// Deliberately a policy the walk carries rather than a property of the writer
/// queue: the queue's depth is a host-MEMORY bound (blocks in flight), while
/// this is a TURN-TAIL bound (how much of the prompt one turn is willing to pay
/// to persist). Conflating them is what made the old rate move with `Tw`.
pub fn cold_capture_budget() -> (usize, std::time::Duration) {
    *BUDGET.get_or_init(|| {
        let blocks = std::env::var(CAPTURE_BLOCKS_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_CAPTURE_BLOCKS_PER_TURN);
        let millis = std::env::var(CAPTURE_BUDGET_MS_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_CAPTURE_BUDGET_MS);
        (blocks, std::time::Duration::from_millis(millis))
    })
}

/// Lazily open the process-wide cold tier. Returns `None` when the tier
/// cannot be opened (fail-open: inference proceeds without persistence).
pub fn global_cold_cache() -> Option<Arc<ColdCacheManager>> {
    GLOBAL
        .get_or_init(|| match std::env::var(COLD_CACHE_DIR_ENV) {
            Ok(dir) if !dir.is_empty() => open_managed_cold_cache(Path::new(&dir)),
            _ => ColdCacheManager::open_default().ok().map(Arc::new),
        })
        .clone()
}

/// Open the tier in the `mlx-paged-v1` child of `parent`, creating the
/// child when absent. Validation lives in the cold-cache root opener: on
/// unix the child is opened descriptor-relative with `O_NOFOLLOW` (and the
/// manager keeps that dirfd for all later I/O), elsewhere a static pre-open
/// check applies; either way a pre-existing child that is a symlink or not
/// a directory is refused (`None`, fail-open) so the tier's chmod/temp
/// cleanup/eviction can never follow a planted link into a foreign
/// directory.
fn open_managed_cold_cache(parent: &Path) -> Option<Arc<ColdCacheManager>> {
    ColdCacheManager::open_default_at(parent.join(MANAGED_SUBDIR))
        .ok()
        .map(Arc::new)
}

/// Pin the capture budget directly, for integration tests that need a specific
/// walk depth. Returns `false` if the budget was already resolved.
///
/// Exists so a test harness does not have to call `std::env::set_var`. Both
/// values here are read through a `OnceLock` on first use, so a harness that
/// wanted to force them had to write the process environment — and every
/// caller is an `#[tokio::test(flavor = "multi_thread")]`, whose worker pool is
/// already running when the test body executes. Serializing test CASES with
/// `--test-threads=1` does not retire those threads, so the write never
/// satisfied the Unix contract for `setenv` and was undefined behaviour that
/// could manifest as unrelated flakiness.
///
/// The `bool` matters as much as the safety: a budget that was already
/// resolved to something ELSE is exactly the silent no-op where the harness
/// believes it pinned a depth and the run used the 128-block default instead.
/// Callers must assert on it.
///
/// Returns `true` when the effective budget equals the requested one, so a
/// SECOND identical call is a no-op rather than a conflict. That is not a
/// convenience: `gemma4_cold_tier_parity.rs` ships two `#[ignore]`d gates in
/// one binary and documents running them together as supported, and each one
/// installs the same constants. `false` therefore means what it should — the
/// process is configured differently from what this caller asked for.
pub fn install_cold_capture_budget(blocks: usize, budget: std::time::Duration) -> bool {
    let requested = (blocks, budget);
    *BUDGET.get_or_init(|| requested) == requested
}

/// Pin the cold-tier root directly; the [`install_cold_capture_budget`]
/// rationale applies verbatim, including idempotence on a repeat call with the
/// same directory.
///
/// Returns `false` when the tier is already open somewhere else, OR when the
/// managed child could not be opened at all — `open_managed_cold_cache` returns
/// `None` on a refused or unwritable `mlx-paged-v1`, and `GLOBAL.set(None)`
/// still succeeds, so reporting on the `set` alone would tell the caller its
/// cache is installed while the tier is DISABLED. A harness that believed that
/// would run its whole gate and fail with "restore did not engage", pointing
/// the reader at the restore path instead of at the setup that never opened.
/// The root [`install_cold_cache_root`] opened the tier at, if it has been
/// opened by an install at all.
///
/// Exists so a caller that would otherwise (re)create its root directory can
/// tell that a live manager is already holding a DESCRIPTOR for that path.
/// Deleting and recreating the same pathname leaves the manager pointed at an
/// unlinked directory, and on unix every name lookup there fails with ENOENT —
/// `openat`, `renameat`, `unlinkat`, `statat` — while `fsync` and `getdents`
/// still succeed. The cache then stores nothing and restores nothing, and the
/// pathname check alone cannot see it.
pub fn installed_cold_cache_root() -> Option<&'static Path> {
    INSTALLED_ROOT.get().map(PathBuf::as_path)
}

pub fn install_cold_cache_root(parent: &Path) -> bool {
    if let Some(installed) = INSTALLED_ROOT.get() {
        // Only this function ever sets `INSTALLED_ROOT`, and it does so only
        // after a successful OPEN — so reaching here means an earlier install
        // really did put a live manager at this path.
        return installed == parent;
    }
    let Some(manager) = open_managed_cold_cache(parent) else {
        return false;
    };
    if GLOBAL.set(Some(manager)).is_err() {
        return false;
    }
    let _ = INSTALLED_ROOT.set(parent.to_path_buf());
    true
}

/// Counter snapshot of the global tier for Rust-side consumers (per-turn
/// trace deltas). `None` while the tier is uninitialized or disabled;
/// never forces the tier open.
pub fn cold_cache_stats_snapshot() -> Option<ColdCacheStats> {
    GLOBAL.get()?.as_ref().map(|manager| manager.stats())
}

/// Sidecar-write accounting for the recurrent/sliding state that lives
/// OUTSIDE the paged K/V pool.
///
/// `ColdCacheStats` counts block writes and cannot distinguish them from
/// sidecar writes, and a turn that returns before `enqueue_sidecar` is
/// invisible there entirely. Without these a family whose sidecar is never
/// written looks exactly like a family that needs no sidecar: both report clean
/// block traffic and a restore that quietly reuses nothing.
///
/// These belong in `ColdCacheStats` alongside the block counters the dashboard
/// and the parity harness already read — a manager is in hand at every record
/// site, so nothing here needs to outlive it. They live in this crate only
/// because `ColdCacheStats` is defined in `mlx-paged-attn`, which this change
/// may not touch. The cost of that split is real and unfixed here: the counts
/// are per-process, so a host running several sessions cannot attribute a skip
/// to one of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdSidecarTelemetry {
    /// Turns that reached a family's sidecar capture at all. Every other counter
    /// here is a sub-count of this one, so it is what separates "the capture ran
    /// and declined" from "the turn's finalize path never calls the capture" —
    /// the exact confusion a planned-MTP turn produced while its manual finalize
    /// had no capture hook.
    pub capture_reached: u64,
    /// Turns whose persisted K/V chain covered no whole block of the request,
    /// so there was no prefix to anchor recurrent state under at all.
    pub chain_empty: u64,
    /// Turns whose chain did cover blocks, but where no retained in-memory
    /// checkpoint sat at or below its reach.
    pub boundary_skips: u64,
    /// Turns that selected a boundary but found that exact chain already on
    /// disk, so nothing was written and nothing needed to be.
    ///
    /// Its own counter rather than silence, because silence made a HEALTHY run
    /// wear the signature of a broken one. The steady state of a repeated
    /// prompt is: the first turn that can reach a rung enqueues it, and every
    /// later turn re-selects the SAME rung and dedups here. A window that
    /// starts after that first turn therefore sees `enqueued == 0` while the
    /// per-turn shallow boundaries it could not reach still count as
    /// `boundary_skips`, which is bit-for-bit the "the ladder collapsed to its
    /// deepest rung" signature the parity harness triages on. Only this
    /// counter tells the two apart.
    pub already_persisted: u64,
    /// Sidecars handed to the bounded writer queue.
    pub enqueued: u64,
    /// Sidecars the bounded writer queue refused because it was full.
    pub queue_drops: u64,
    /// Restored sidecars a family actually INSTALLED as its live per-turn state.
    ///
    /// The only counter on the read side, and it exists because every other
    /// signal a restore emits is satisfiable with the sidecar thrown away.
    /// A family can reject an otherwise readable sidecar and fall through to a
    /// full O(prefix) recurrent replay that produces CORRECT state — so
    /// `cached_tokens`, `hits`, `corruptions`, and text/`num_tokens` parity all
    /// stay exactly as they were. Without this counter a regression from
    /// "restored and used" to "restored and re-derived from scratch" is
    /// invisible, and that regression is the whole feature.
    pub installed: u64,
}

/// The counters behind [`ColdSidecarTelemetry`].
///
/// A type rather than loose statics so a test can exercise a fresh, isolated
/// instance and assert exact deltas — the only assertion that catches a
/// recorder wired to the wrong field.
#[derive(Debug, Default)]
pub struct ColdSidecarCounters {
    capture_reached: AtomicU64,
    chain_empty: AtomicU64,
    boundary_skips: AtomicU64,
    already_persisted: AtomicU64,
    enqueued: AtomicU64,
    queue_drops: AtomicU64,
    installed: AtomicU64,
}

impl ColdSidecarCounters {
    const fn new() -> Self {
        Self {
            capture_reached: AtomicU64::new(0),
            chain_empty: AtomicU64::new(0),
            boundary_skips: AtomicU64::new(0),
            already_persisted: AtomicU64::new(0),
            enqueued: AtomicU64::new(0),
            queue_drops: AtomicU64::new(0),
            installed: AtomicU64::new(0),
        }
    }

    /// Record a turn that entered a family's sidecar capture. Recorded first
    /// thing in the capture, before any of its skip arms.
    pub fn record_capture_reached(&self) {
        self.capture_reached.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a turn whose persisted K/V chain covered no whole block.
    pub fn record_chain_empty(&self) {
        self.chain_empty.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a turn whose sidecar capture found no usable boundary under the
    /// chain's reach.
    pub fn record_boundary_skip(&self) {
        self.boundary_skips.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a turn whose selected chain was already on disk.
    pub fn record_already_persisted(&self) {
        self.already_persisted.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a sidecar the writer queue accepted.
    pub fn record_enqueued(&self) {
        self.enqueued.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a sidecar the writer queue refused because it was full.
    pub fn record_queue_drop(&self) {
        self.queue_drops.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a restored sidecar a family installed as its live per-turn state.
    ///
    /// Recorded at the point of no return — after the decoded caches have
    /// replaced `self.caches`, so no later `Ok(false)` arm can undo it and a
    /// decode failure (which returns `Err` and fails the turn) never reaches it.
    pub fn record_install(&self) {
        self.installed.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> ColdSidecarTelemetry {
        let load = |value: &AtomicU64| value.load(Ordering::Relaxed);
        ColdSidecarTelemetry {
            capture_reached: load(&self.capture_reached),
            chain_empty: load(&self.chain_empty),
            boundary_skips: load(&self.boundary_skips),
            already_persisted: load(&self.already_persisted),
            enqueued: load(&self.enqueued),
            queue_drops: load(&self.queue_drops),
            installed: load(&self.installed),
        }
    }
}

static SIDECAR_COUNTERS: ColdSidecarCounters = ColdSidecarCounters::new();

/// The counters the capture paths record into.
pub fn cold_sidecar_counters() -> &'static ColdSidecarCounters {
    &SIDECAR_COUNTERS
}

/// Process-wide sidecar counters. Unlike `cold_cache_stats_snapshot` these read
/// without forcing the tier open.
pub fn cold_sidecar_telemetry() -> ColdSidecarTelemetry {
    SIDECAR_COUNTERS.snapshot()
}

/// Consume, validate, and transactionally install one restored auxiliary payload.
///
/// A rejected payload stays consumed so it cannot be reconsidered later in the
/// turn. Any mismatch degrades to a cache miss; no caller may install state at a
/// different boundary or under a geometry derived from another checkpoint.
///
/// This is the MLX equivalent of vLLM's cache coordinator handing the model
/// runner one already-matched cache group. The family callback still decodes
/// and seats its architecture-specific GDN, ShortConv, or sliding tensors, but
/// the shared transaction owns the validation and success commit. Returning
/// `Ok(None)` declines the payload without advancing install telemetry;
/// returning `Err` fails the turn without claiming the state became live.
pub(crate) fn try_install_cold_sidecar<T>(
    restored: Option<ColdSidecar>,
    expected_layout: &ColdSidecarLayout,
    install: impl FnOnce(&[Vec<u8>], u32) -> napi::Result<Option<T>>,
) -> napi::Result<Option<T>> {
    let Some(sidecar) = restored else {
        return Ok(None);
    };
    if expected_layout.boundary_tokens == 0 || &sidecar.layout != expected_layout {
        return Ok(None);
    }
    let installed = install(&sidecar.tensors, sidecar.layout.boundary_tokens)?;
    if installed.is_some() {
        cold_sidecar_counters().record_install();
    }
    Ok(installed)
}

/// Serializes tests that assert on a DELTA of the process-wide counters.
///
/// `SIDECAR_COUNTERS` is one static shared by every test thread, and cargo runs
/// tests in parallel. Two tests that each assert "my call moved this counter by
/// exactly one" can both be correct and still fail, or worse pass while a bug
/// hides in the other's increment. Every test that reads a global delta holds
/// this for the whole read-act-read window.
#[cfg(test)]
pub(crate) fn sidecar_counter_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Model families whose paged prefix blocks can be restored from the SSD
/// cold tier soundly. The single source of truth on the native side, and the
/// exact mirror of `COLD_TIER_RESTORE_FAMILIES` in
/// `packages/agent/src/cold-tier.ts`; the two gate the same
/// decision from opposite ends, so a test asserts they never drift.
///
/// A family belongs here only when EVERY piece of per-token state its forward
/// pass carries between turns is reconstructible from the tier — either because
/// it all lives inside the paged pool, or because the part that does not is
/// persisted alongside as a `ColdSidecar` and the restore reconciles down to a
/// boundary that sidecar actually backs:
///
///  * `qwen3` (dense) sizes its pool over all layers, so the pool holds the
///    complete KV for the prefix and needs no sidecar
///    (`ColdContextBacking::KvOnly`).
///  * `gemma4` owns full- and sliding-attention state in separate paged groups.
///    The full-attention chain is the authority; a `ColdGroup::SlidingWindow`
///    sidecar stores every sliding group at the same exact block boundary. A
///    restore installs every group atomically or discards the candidate.
///  * `muse_glimmer` uses the same grouped hybrid contract: its 13 full layers
///    own the persisted K/V chain and one sidecar restores all 39 sliding
///    layers at the reconciled boundary.
///  * `qwen3_5` / `qwen3_5_moe` are not here: their KV reaches the SSD only
///    under a DFlash2 state object of the model's own tier
///    (`crate::disk_tier`), never through this process tier.
///  * `lfm2` / `lfm2_moe` keep ShortConv recurrent state outside the full-
///    attention pool. `ColdGroup::ConvState` serializes that state at the same
///    exact boundary as the K/V chain, so missing or malformed auxiliary state
///    reconciles to a smaller backed boundary or zero.
///
/// Widening this list is a correctness decision, never a perf one, and it is
/// authorized by exactly one thing: the family's restart-parity gate
/// (`crates/mlx-core/tests/cold_tier_parity_harness.rs`) passing on real
/// weights with `hits > 0` and `corruptions == 0`.
const COLD_RESTORE_FAMILIES: &[&str] = &["qwen3", "gemma4", "muse_glimmer", "lfm2", "lfm2_moe"];

/// Whether the cold tier may restore persisted paged blocks for `model_type`
/// (see [`COLD_RESTORE_FAMILIES`]). Fails closed: an unknown or misspelled
/// family is unsupported, so the tier stays off and the prefix is recomputed.
pub fn cold_restore_supported(model_type: &str) -> bool {
    COLD_RESTORE_FAMILIES.contains(&model_type)
}

/// The native cold-restore allowlist, exposed so a test can assert it agrees
/// exactly with the TypeScript `COLD_TIER_RESTORE_FAMILIES` set.
#[napi]
pub fn cold_restore_families() -> Vec<String> {
    COLD_RESTORE_FAMILIES
        .iter()
        .map(|family| (*family).to_string())
        .collect()
}

// ---------------------------------------------------------------------------
// Load-time guard shared by every family that attaches a cold tier
// ---------------------------------------------------------------------------
//
// The fingerprint above describes the bytes it READ; these helpers are what
// let a loader prove those are the same bytes its mmap actually took. They
// live here rather than in one family's persistence module because every
// family attaching a `ColdTierContext` owes the identical bracket, and two
// copies of a fail-safe check drift into one copy of a fail-open one.

/// Filesystem identity of one weight shard, used to detect a mid-load
/// model-directory swap. `dev`/`ino` change when a separate process
/// reinstalls a shard as a new file (the common reinstall pattern), and
/// `len`/`mtime` catch an in-place rewrite. Equality across a snapshot pair
/// means the mmap'd inode is still the file the cold-tier fingerprint will
/// read.
#[derive(PartialEq)]
pub(crate) struct ShardIdentity {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
    #[cfg(not(unix))]
    mtime: Option<std::time::SystemTime>,
}

impl ShardIdentity {
    pub(crate) fn from_metadata(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            ShardIdentity {
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                mtime: meta.mtime(),
                mtime_nsec: meta.mtime_nsec(),
            }
        }
        #[cfg(not(unix))]
        {
            ShardIdentity {
                len: meta.len(),
                mtime: meta.modified().ok(),
            }
        }
    }

    fn fingerprint_component(&self) -> Vec<u8> {
        let mut out = self.len.to_le_bytes().to_vec();
        #[cfg(unix)]
        {
            out.extend_from_slice(&self.dev.to_le_bytes());
            out.extend_from_slice(&self.ino.to_le_bytes());
            out.extend_from_slice(&self.mtime.to_le_bytes());
            out.extend_from_slice(&self.mtime_nsec.to_le_bytes());
        }
        #[cfg(not(unix))]
        {
            let nanos = self
                .mtime
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            out.extend_from_slice(&nanos.to_le_bytes());
        }
        out
    }
}

/// The files a load takes its weights from: the `.safetensors` shards of a
/// directory, or the GGUF files a preload read (main, then companion).
#[derive(Clone, Copy)]
pub(crate) enum CheckpointFiles<'a> {
    Dir(&'a Path),
    Gguf(&'a GgufIdentity),
}

impl<'a> CheckpointFiles<'a> {
    pub(crate) fn new(dir: &'a Path, gguf: Option<&'a GgufIdentity>) -> Self {
        gguf.map_or(Self::Dir(dir), Self::Gguf)
    }

    pub(crate) fn label(&self) -> std::path::Display<'a> {
        match *self {
            Self::Dir(dir) => dir.display(),
            Self::Gguf(identity) => identity
                .files
                .first()
                .map_or(Path::new(""), |file| file.path.as_path())
                .display(),
        }
    }

    fn snapshot(&self) -> Option<HashMap<String, ShardIdentity>> {
        match *self {
            Self::Dir(dir) => snapshot_shard_identities(dir),
            Self::Gguf(identity) => identity
                .files
                .iter()
                .map(|file| {
                    let meta = fs::metadata(&file.path).ok()?;
                    Some((
                        file.path.to_string_lossy().into_owned(),
                        ShardIdentity::from_metadata(&meta),
                    ))
                })
                .collect(),
        }
    }
}

/// Snapshot the on-disk identity of every top-level `.safetensors` shard in
/// `dir` — the SAME shard set the cold-tier fingerprint
/// (`cold_tier::build_model_fingerprint` → `shard_file_names`) covers.
///
/// Returns `None` if the directory or any shard's metadata cannot be read;
/// the caller treats `None` as "changed" and leaves cold persistence off
/// (fail-safe). Keyed by file name so an added/removed shard between two
/// snapshots also compares unequal.
pub(crate) fn snapshot_shard_identities(dir: &Path) -> Option<HashMap<String, ShardIdentity>> {
    let mut identities = HashMap::new();
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.ends_with(".safetensors") {
            continue;
        }
        // `metadata` follows symlinks, matching the fingerprint's shard reads.
        let meta = fs::metadata(entry.path()).ok()?;
        identities.insert(name, ShardIdentity::from_metadata(&meta));
    }
    Some(identities)
}

/// True only if the shard identity is provably unchanged across all three
/// bracketing snapshots: before the mmap, right after the mmap, and after the
/// cold-tier fingerprint has read the shards. Any `None` (a shard/directory
/// that could not be stat'd at some checkpoint) or any difference means the
/// mmap'd bytes might not be the bytes the fingerprint described, so the caller
/// must leave cold persistence off (fail-safe).
///
/// Requiring equality across the full bracket rejects the atomic-rename swap
/// (a reinstall changes dev/ino, and an in-place rewrite changes len/mtime, so
/// at least one snapshot differs). It does NOT prove *continuous* identity: a
/// coordinated local ABA swap — shard A present for the before/at snapshots,
/// replaced by B only while the fingerprint reads it, then A restored before
/// the final snapshot — makes all three snapshots compare equal yet binds A's
/// stat identity to B's fingerprinted bytes. That residual is accepted and out
/// of scope; closing it soundly would require the fingerprint to hash the same
/// held fd that backs the loaded arrays (an fd-coupled loader restructure), not
/// point-in-time stat snapshots.
///
/// The bracket also covers materialization, not just the mmap. MLX reads shard
/// bytes lazily through a held `O_RDONLY` fd, so a same-inode in-place rewrite
/// after the identity read used to bind persisted KV to bytes the model never
/// ran. Every loader now materializes its weights BEFORE building the
/// fingerprint — enforced by the `WeightsResident` witness
/// `build_model_fingerprint` demands — so the third snapshot lands after the
/// bulk `pread`, and a rewrite anywhere in `[before-mmap .. after-fingerprint]`
/// changes a shard's len or mtime and fails this check closed. The residuals
/// that remain are the coordinated ABA swap above and the mtime-preserving
/// same-size swap; both would need the same fd-coupled fingerprint to close and
/// stay out of scope.
pub(crate) fn shard_identities_stable(
    before_mmap: &Option<HashMap<String, ShardIdentity>>,
    at_mmap: &Option<HashMap<String, ShardIdentity>>,
    after_fingerprint: &Option<HashMap<String, ShardIdentity>>,
) -> bool {
    match (before_mmap, at_mmap, after_fingerprint) {
        (Some(before), Some(at), Some(after)) => before == at && at == after,
        _ => false,
    }
}

pub(crate) struct CheckpointLoadGuard<'a> {
    files: CheckpointFiles<'a>,
    enabled: bool,
    before_read: Option<HashMap<String, ShardIdentity>>,
    after_read: Option<HashMap<String, ShardIdentity>>,
}

impl<'a> CheckpointLoadGuard<'a> {
    pub(crate) fn before_read(files: CheckpointFiles<'a>, enabled: bool) -> Self {
        Self {
            files,
            enabled,
            before_read: if enabled { files.snapshot() } else { None },
            after_read: None,
        }
    }

    pub(crate) fn record_read(&mut self) {
        self.after_read = if self.enabled {
            self.files.snapshot()
        } else {
            None
        };
    }

    pub(crate) fn stable_after_fingerprint(&self) -> bool {
        self.enabled
            && shard_identities_stable(&self.before_read, &self.after_read, &self.files.snapshot())
    }
}

/// The env default of the paged KV disk cache switch (`persistPagedCache`).
pub(crate) const PERSIST_PAGED_CACHE_ENV: &str = "MLX_PERSIST_PAGED_CACHE";

/// Lenient boolean parse for the `MLX_PERSIST_PAGED_CACHE` override.
/// `1/true/on/yes` → `Some(true)`, `0/false/off/no` → `Some(false)`
/// (case-insensitive, surrounding whitespace ignored); anything else →
/// `None` so the caller falls through to the config alias.
pub(crate) fn parse_bool_env(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Resolve whether cold KV persistence is on, with precedence
/// **explicit config > env > off**. An *explicit* per-model config decision
/// (`persist_paged_cache` / `persistPagedCache` present as a bool, i.e.
/// `Some`) is authoritative and wins over the environment: a model's own
/// `persist_paged_cache: false` beats an ambient `MLX_PERSIST_PAGED_CACHE`
/// default. The `MLX_PERSIST_PAGED_CACHE` environment variable only supplies a
/// default when the config is unset (`None`), so a direct library caller —
/// which has no config plumbing — can still enable or disable persistence,
/// matching the Phase-A "per-model config + env override, off by default at
/// library level" contract. With neither an explicit config nor a recognized
/// env value, persistence is off. `env_value` is passed in (rather than read
/// here) so the precedence logic is unit-testable without mutating
/// process-global env.
pub(crate) fn resolve_persist_cold(
    model_type: &str,
    env_value: Option<&str>,
    config_flag: Option<bool>,
) -> bool {
    // The family allowlist is the single source of truth for whether the cold
    // tier may engage, enforced HERE at the native choke point rather than only
    // in the agent. A family that is off the list never persists or restores a
    // cold tier — not via an explicit `persist_paged_cache` config, not via
    // `MLX_PERSIST_PAGED_CACHE`, not via any direct library caller that bypasses
    // the agent entirely. A family's loader may wire a full cold bracket ahead
    // of proving it; this gate keeps that bracket dormant until the family is
    // admitted, so an unproven path can never be exercised in the field.
    if !cold_restore_supported(model_type) {
        return false;
    }
    if let Some(explicit) = config_flag {
        return explicit;
    }
    env_value.and_then(parse_bool_env).unwrap_or(false)
}

/// Filename the dashboard downloader writes as the last step of an atomic
/// publish (see `packages/dashboard/src/download.ts`). Carries the pinned
/// HuggingFace commit `revision` — an immutable content identity for the
/// whole snapshot — plus the list of `files` the snapshot contains.
const DOWNLOAD_COMPLETE_MARKER: &str = ".mlx-download-complete.json";

/// Read-buffer size for the single-threaded streaming shard digest (`<= 16 MiB`).
/// Bounds peak memory regardless of shard size.
const FULL_DIGEST_CHUNK: usize = 1024 * 1024;

/// Shard size threshold above which `full_shard_digest` overlaps disk reads
/// with SHA-256 hashing via a bounded 2-slot ping-pong buffer channel.
const DOUBLE_BUFFER_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024;

/// Chunk size for the double-buffered large-shard reader (`4 MiB` × 2 buffers =
/// `8 MiB` bounded peak host memory per shard).
const DOUBLE_BUFFER_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Upper bound on concurrent shard hashing threads in `push_dir_identity`.
const PARALLEL_SHARD_MAX_WORKERS: usize = 8;

/// Cache geometry whose drift must invalidate persisted blocks.
pub(crate) struct ColdTierGeometry {
    pub block_size: u64,
    pub num_layers: u64,
    pub num_kv_heads: u64,
    pub head_size: u64,
    pub cache_dtype: String,
}

/// Build the cold-tier fingerprint for a model directory, binding it to the
/// COMPLETE weight identity of every shard rather than a sampled slice.
///
/// Two same-architecture finetunes of the same base normally have identical
/// shard filenames AND identical byte sizes (same tensor shapes), so a
/// name+size fingerprint would collide and let one model restore the other's
/// persisted KV for a shared token prefix — silent output corruption. A
/// windowed sample of each shard is not enough either: two checkpoints that
/// differ only in an UNSAMPLED tensor between the windows would still collide.
/// The identity must therefore be complete. Two paths deliver that, both
/// sound and both deterministic:
///
///  * **Manifest path (cheap, preferred).** When the dashboard download marker
///    is present, pins an immutable commit `revision`, and its `files` list
///    covers every on-disk shard, that repo+revision cryptographically
///    identifies the exact bytes of the whole snapshot — so the weight bytes
///    need not be read at all. This is the common case (catalog models
///    installed via the dashboard downloader). Each shard's on-disk size AND
///    modification time (nanoseconds) are folded in from the metadata already
///    read, so any out-of-band write that changes a shard's size OR mtime
///    yields a different key (safe miss) instead of silently reusing another
///    revision's persisted KV. The only residual evasion — a deliberate
///    mtime-preserving, same-size in-place swap — is out of scope (the sound
///    alternative, a full per-load digest, is a deliberate cold-cache perf
///    non-goal here).
///  * **Full-digest fallback (sound, O(weight bytes)).** Otherwise stream a
///    SHA-256 over each shard's entire bytes. This runs once per model load,
///    only when persistence is enabled and no trusted manifest covers the
///    shards, so a manually-placed checkpoint without a marker pays a one-time
///    full hash at load. Correct KV identity outweighs that one-time cost.
///
/// The weight_map index and geometry are folded in additively either way.
///
/// Returns `None` when the directory holds no shard, or when a shard on the
/// full-digest path cannot be read to completion: the caller then leaves
/// persistence OFF (fail-safe) rather than persisting under a partial identity
/// that could collide with another model.
///
/// **Ordering contract (lazy materialization).** MLX reads shard bytes lazily:
/// the loader holds one `O_RDONLY` fd per shard and the bulk bytes arrive at
/// `array::memory::materialize_weights`. An identity read before that pass
/// describes bytes a same-inode in-place rewrite can still replace, and — unlike
/// the mtime-preserving swap guarded above — such a rewrite need not preserve
/// mtime, because no identity snapshot would follow it. Nothing corrects a wrong
/// identity later: `cold_cache` compares a stored object's fingerprint against
/// the ATTACH-TIME value, never a re-derived one.
///
/// So this function requires a [`WeightsResident`] witness, which only
/// `materialize_weights` can mint. Every loader must materialize first, and the
/// compiler enforces it. A witness that materialized nothing is refused, so an
/// empty `materialize_weights(&[])` cannot launder the ordering.
pub(crate) fn build_model_fingerprint(
    model_type: &str,
    files: CheckpointFiles<'_>,
    config_json: Option<&[u8]>,
    geometry: &ColdTierGeometry,
    weights: &WeightsResident,
) -> Option<ColdCacheFingerprint> {
    // A zero-coverage witness proves nothing about the shards this identity is
    // about to read, so fail safe rather than bind KV to unread weights.
    if weights.bytes() == 0 {
        tracing::warn!(
            "cold-tier persistence disabled for {}: the weight-materialization \
             witness covers {} arrays / {} bytes, so the shard bytes this identity reads \
             are not provably the bytes the model runs",
            files.label(),
            weights.arrays(),
            weights.bytes(),
        );
        return None;
    }

    let mut components: Vec<Vec<u8>> = vec![model_type.as_bytes().to_vec()];
    if let Some(cfg) = config_json {
        components.push(cfg.to_vec());
    }
    match files {
        CheckpointFiles::Dir(dir) => push_dir_identity(dir, &mut components)?,
        CheckpointFiles::Gguf(identity) => push_gguf_identity(identity, &mut components)?,
    }

    components.push(geometry.block_size.to_le_bytes().to_vec());
    components.push(geometry.num_layers.to_le_bytes().to_vec());
    components.push(geometry.num_kv_heads.to_le_bytes().to_vec());
    components.push(geometry.head_size.to_le_bytes().to_vec());
    components.push(geometry.cache_dtype.clone().into_bytes());

    Some(ColdCacheFingerprint::from_components(
        components.iter().map(|c| c.as_slice()),
    ))
}

/// The weights were read from these GGUFs at load (the preload's open and
/// after-read fstat matched the prepare-time identity), so the identity binds
/// the import contract, each file's prepare identity and header digest, and
/// its stat now. A full data digest would read every weight byte again.
fn push_gguf_identity(identity: &GgufIdentity, components: &mut Vec<Vec<u8>>) -> Option<()> {
    if identity.files.is_empty() {
        return None;
    }
    components.push(b"cold-identity:gguf:v1\0".to_vec());
    components.push(identity.contract.as_bytes().to_vec());
    for file in &identity.files {
        let meta = fs::metadata(&file.path).ok()?;
        components.push(file.path.as_os_str().as_encoded_bytes().to_vec());
        components.push(file.source_identity.as_bytes().to_vec());
        components.push(file.header_digest.to_vec());
        components.push(ShardIdentity::from_metadata(&meta).fingerprint_component());
    }
    Some(())
}

/// Directory identities ([`push_dir_identity`]) this process read.
#[cfg(test)]
pub(crate) static IDENTITY_READS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn push_dir_identity(dir: &Path, components: &mut Vec<Vec<u8>>) -> Option<()> {
    #[cfg(test)]
    IDENTITY_READS.fetch_add(1, Ordering::Relaxed);
    // Deterministic (sorted) shard enumeration. A missing/unreadable directory
    // or an empty shard set means there is no weight content to bind to.
    let shard_names = shard_file_names(dir)?;
    if shard_names.is_empty() {
        return None;
    }

    let manifest = read_download_manifest(dir);
    let trusted = manifest
        .as_ref()
        .filter(|m| m.covers_all_shards(&shard_names));

    match trusted {
        // Cheap manifest identity: the immutable repo+revision pins the exact
        // snapshot bytes, so shard bytes are NOT read. Names, sizes, and
        // modification times come from the SAME metadata (no data read) and
        // guard against an on-disk shard swap: any out-of-band write that
        // changes a shard's size OR mtime yields a different key (safe miss),
        // so a same-size in-place rewrite can no longer silently reuse another
        // revision's persisted KV. A shard whose mtime cannot be read disables
        // the cheap path for this load (`?` -> None, fail-safe) rather than
        // trusting it.
        Some(m) => {
            components.push(b"cold-identity:manifest:v1\0".to_vec());
            for name in &shard_names {
                let meta = std::fs::metadata(dir.join(name)).ok()?;
                let size = meta.len();
                let mtime_nanos = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos())?;
                components.push(name.as_bytes().to_vec());
                components.push(size.to_le_bytes().to_vec());
                components.push(mtime_nanos.to_le_bytes().to_vec());
            }
            components.push(m.identity_bytes());
        }
        // Sound fallback: a full streaming digest of every shard's bytes. A
        // single shard that cannot be read to completion disables persistence.
        None => {
            components.push(b"cold-identity:full-digest:v1\0".to_vec());
            if shard_names.len() == 1 {
                let name = &shard_names[0];
                let (size, digest) = full_shard_digest(&dir.join(name))?;
                components.push(name.as_bytes().to_vec());
                components.push(size.to_le_bytes().to_vec());
                components.push(digest.to_vec());
            } else {
                let next_idx = AtomicUsize::new(0);
                let failed = AtomicBool::new(false);
                let mut results: Vec<Option<(u64, [u8; 32])>> = vec![None; shard_names.len()];
                let worker_count = std::thread::available_parallelism()
                    .map_or(4, |n| n.get())
                    .clamp(1, PARALLEL_SHARD_MAX_WORKERS)
                    .min(shard_names.len());
                let per_worker = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(worker_count);
                    for _ in 0..worker_count {
                        let next_idx = &next_idx;
                        let failed = &failed;
                        let shard_names = &shard_names;
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                if failed.load(Ordering::Acquire) {
                                    break;
                                }
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= shard_names.len() {
                                    break;
                                }
                                match full_shard_digest(&dir.join(&shard_names[idx])) {
                                    Some(res) => local.push((idx, res)),
                                    None => {
                                        failed.store(true, Ordering::Release);
                                        break;
                                    }
                                }
                            }
                            local
                        }));
                    }
                    let mut collected = Vec::with_capacity(handles.len());
                    for handle in handles {
                        match handle.join() {
                            Ok(local) => collected.push(local),
                            Err(_) => failed.store(true, Ordering::Release),
                        }
                    }
                    collected
                });
                if failed.load(Ordering::Acquire) {
                    return None;
                }
                for local in per_worker {
                    for (idx, res) in local {
                        results[idx] = Some(res);
                    }
                }
                for (name, res) in shard_names.iter().zip(results) {
                    let (size, digest) = res?;
                    components.push(name.as_bytes().to_vec());
                    components.push(size.to_le_bytes().to_vec());
                    components.push(digest.to_vec());
                }
            }
            // A present-but-incomplete marker still contributes its revision
            // additively; a stronger identity than the bytes alone never hurts.
            if let Some(m) = &manifest {
                components.push(b"download-marker\0".to_vec());
                components.push(m.identity_bytes());
            }
        }
    }

    // Additive: the weight_map index encodes the tensor->shard layout. Read
    // without touching weight bytes; absent for single-shard checkpoints.
    if let Ok(index_bytes) = std::fs::read(dir.join("model.safetensors.index.json")) {
        components.push(b"index.json\0".to_vec());
        components.push(index_bytes);
    }
    Some(())
}

/// Sorted file names of every top-level `.safetensors` shard in `dir`.
/// `None` only if the directory itself cannot be read.
fn shard_file_names(dir: &Path) -> Option<Vec<String>> {
    let read_dir = std::fs::read_dir(dir).ok()?;
    let mut names: Vec<String> = read_dir
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| name.ends_with(".safetensors"))
        .collect();
    names.sort();
    Some(names)
}

#[cfg(windows)]
struct CngSha256 {
    alg: windows_sys::Win32::Security::Cryptography::BCRYPT_ALG_HANDLE,
    hash: windows_sys::Win32::Security::Cryptography::BCRYPT_HASH_HANDLE,
    _hash_object: Box<[u8]>,
    failed: bool,
}

#[cfg(windows)]
impl Drop for CngSha256 {
    fn drop(&mut self) {
        use windows_sys::Win32::Security::Cryptography::{
            BCryptCloseAlgorithmProvider, BCryptDestroyHash,
        };
        // Destroy the hash handle BEFORE `_hash_object` is freed by field drop,
        // and close the algorithm provider last so handles never leak on early
        // return or unwind.
        unsafe {
            if !self.hash.is_null() {
                let _ = BCryptDestroyHash(self.hash);
                self.hash = std::ptr::null_mut();
            }
            if !self.alg.is_null() {
                let _ = BCryptCloseAlgorithmProvider(self.alg, 0);
                self.alg = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(windows)]
impl CngSha256 {
    fn new() -> Option<Self> {
        use windows_sys::Win32::Security::Cryptography::{
            BCRYPT_OBJECT_LENGTH, BCRYPT_SHA256_ALGORITHM, BCryptCreateHash, BCryptGetProperty,
            BCryptOpenAlgorithmProvider,
        };
        let mut alg = std::ptr::null_mut();
        let status = unsafe {
            BCryptOpenAlgorithmProvider(&mut alg, BCRYPT_SHA256_ALGORITHM, std::ptr::null(), 0)
        };
        if status < 0 || alg.is_null() {
            return None;
        }
        let mut state = Self {
            alg,
            hash: std::ptr::null_mut(),
            _hash_object: Box::new([]),
            failed: false,
        };
        let mut obj_len: u32 = 0;
        let mut cb_result: u32 = 0;
        let status = unsafe {
            BCryptGetProperty(
                state.alg,
                BCRYPT_OBJECT_LENGTH,
                (&mut obj_len as *mut u32).cast::<u8>(),
                std::mem::size_of::<u32>() as u32,
                &mut cb_result,
                0,
            )
        };
        if status < 0 || obj_len == 0 {
            return None;
        }
        state._hash_object = vec![0u8; obj_len as usize].into_boxed_slice();
        let status = unsafe {
            BCryptCreateHash(
                state.alg,
                &mut state.hash,
                state._hash_object.as_mut_ptr(),
                obj_len,
                std::ptr::null(),
                0,
                0,
            )
        };
        if status < 0 || state.hash.is_null() {
            return None;
        }
        Some(state)
    }

    fn update(&mut self, data: &[u8]) {
        use windows_sys::Win32::Security::Cryptography::BCryptHashData;
        if self.failed || data.is_empty() {
            return;
        }
        // `BCryptHashData` takes a `u32` byte length; chunk to stay well within bounds.
        for chunk in data.chunks(1 << 30) {
            let status =
                unsafe { BCryptHashData(self.hash, chunk.as_ptr(), chunk.len() as u32, 0) };
            if status < 0 {
                self.failed = true;
                return;
            }
        }
    }

    fn finalize(self) -> Option<[u8; 32]> {
        use windows_sys::Win32::Security::Cryptography::BCryptFinishHash;
        if self.failed {
            return None;
        }
        let mut digest = [0u8; 32];
        let status =
            unsafe { BCryptFinishHash(self.hash, digest.as_mut_ptr(), digest.len() as u32, 0) };
        (status >= 0).then_some(digest)
    }
}

/// Streaming SHA-256 over arbitrary shard bytes.
///
/// On Windows, uses hardware-accelerated Win32 CNG (`bcrypt.dll`, which leverages
/// ARMv8 SHA-256 / x86 SHA-NI instructions where `sha2` falls back to software on
/// Windows ARM64) and transparently falls back to `sha2::Sha256` if CNG init fails.
enum StreamingSha256 {
    #[cfg(windows)]
    Cng(CngSha256),
    Fallback(Sha256),
}

impl StreamingSha256 {
    fn new() -> Self {
        #[cfg(windows)]
        {
            if let Some(cng) = CngSha256::new() {
                return Self::Cng(cng);
            }
        }
        Self::Fallback(Sha256::new())
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            #[cfg(windows)]
            Self::Cng(cng) => cng.update(data),
            Self::Fallback(hasher) => hasher.update(data),
        }
    }

    fn finalize(self) -> Option<[u8; 32]> {
        match self {
            #[cfg(windows)]
            Self::Cng(cng) => cng.finalize(),
            Self::Fallback(hasher) => Some(hasher.finalize().into()),
        }
    }

    #[cfg(all(test, windows))]
    fn is_cng(&self) -> bool {
        matches!(self, Self::Cng(_))
    }
}

/// Content digest for one `.safetensors` shard on the non-manifest fallback path.
///
/// Streams SHA-256 over the ENTIRE file with the stable legacy prefix
/// `b"mlx-node:cold-shard-full:v1\0" || size.to_le_bytes() || file_bytes` for
/// every shard size, preserving bit-for-bit cache identity compatibility across
/// upgrades. Shards larger than [`DOUBLE_BUFFER_THRESHOLD_BYTES`] (`16 MiB`)
/// Alignment for `F_NOCACHE` shard digest reads on Apple Silicon (16 KiB).
const DIGEST_IO_ALIGN: usize = 16 * 1024;

/// 16 KiB-aligned reusable read buffer for `F_NOCACHE` shard SHA-256 digesting.
struct AlignedDigestBuf {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
    layout: std::alloc::Layout,
}

// SAFETY: `AlignedDigestBuf` owns a uniquely allocated heap region with no
// interior mutability or thread-local affinity.
unsafe impl Send for AlignedDigestBuf {}

impl AlignedDigestBuf {
    fn new(min_bytes: usize) -> Option<Self> {
        let len = min_bytes.max(1).next_multiple_of(DIGEST_IO_ALIGN);
        let layout = std::alloc::Layout::from_size_align(len, DIGEST_IO_ALIGN).ok()?;
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = std::ptr::NonNull::new(raw)?;
        Some(Self { ptr, len, layout })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedDigestBuf {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

#[cfg(target_os = "macos")]
fn configure_digest_nocache(file: &File) {
    use std::os::unix::io::AsRawFd;
    // Best-effort UBC bypass + disable speculative sequential readahead so
    // checkpoint SHA-256 fingerprinting does not pollute macOS unified memory.
    unsafe {
        let fd = file.as_raw_fd();
        let _ = libc::fcntl(fd, libc::F_NOCACHE, 1);
        let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
    }
}

#[cfg(not(target_os = "macos"))]
fn configure_digest_nocache(_file: &File) {}

/// Read the next chunk at `offset` into a 16 KiB-aligned buffer without ever
/// issuing an unaligned `pread`. Returns `Ok(n)` bytes read (`0` on EOF).
#[cfg(unix)]
fn read_aligned_chunk(
    file: &File,
    offset: u64,
    buf: &mut AlignedDigestBuf,
) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    loop {
        match file.read_at(buf.as_mut_slice(), offset) {
            Ok(n) => return Ok(n),
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

#[cfg(not(unix))]
fn read_aligned_chunk(
    file: &mut File,
    _offset: u64,
    buf: &mut AlignedDigestBuf,
) -> std::io::Result<usize> {
    loop {
        match file.read(buf.as_mut_slice()) {
            Ok(n) => return Ok(n),
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Digest the entire shard file using `F_NOCACHE` 16 KiB-aligned reads.
///
/// Small shards (`<= 16 MiB`) stream on the caller thread in `1 MiB` aligned
/// chunks; large shards (`> 16 MiB`) overlap disk reads with hashing via a
/// bounded 2-slot `4 MiB` aligned ping-pong channel (`8 MiB` peak memory per
/// shard).
///
/// `File::open` follows symlinks so symlinked checkpoints digest the real bytes.
/// Returns `None` on any hard I/O error, unreadable metadata, or concurrent
/// file-length change (fail-safe).
fn full_shard_digest(path: &Path) -> Option<(u64, [u8; 32])> {
    full_shard_digest_with_params(
        path,
        DOUBLE_BUFFER_THRESHOLD_BYTES,
        DOUBLE_BUFFER_CHUNK_BYTES,
    )
}

fn full_shard_digest_with_params(
    path: &Path,
    double_buffer_threshold: u64,
    double_buffer_chunk_bytes: usize,
) -> Option<(u64, [u8; 32])> {
    #[allow(unused_mut)]
    let mut file = File::open(path).ok()?;
    configure_digest_nocache(&file);
    let size = file.metadata().ok()?.len();

    let mut hasher = StreamingSha256::new();
    hasher.update(b"mlx-node:cold-shard-full:v1\0");
    hasher.update(&size.to_le_bytes());

    if size <= double_buffer_threshold {
        let mut buf = AlignedDigestBuf::new(FULL_DIGEST_CHUNK)?;
        let mut total_read = 0u64;
        loop {
            #[cfg(unix)]
            let n = read_aligned_chunk(&file, total_read, &mut buf).ok()?;
            #[cfg(not(unix))]
            let n = read_aligned_chunk(&mut file, total_read, &mut buf).ok()?;
            if n == 0 {
                break;
            }
            hasher.update(&buf.as_slice()[..n]);
            total_read = total_read.checked_add(n as u64)?;
            if total_read > size {
                return None;
            }
            // A short read (`n < buf.len()`) on a local regular file means EOF
            // was reached within this aligned read; stop here when we have read
            // all `size` bytes so we never issue an unaligned probe at EOF.
            if n < buf.len && total_read == size {
                break;
            }
        }
        if total_read != size {
            return None;
        }
        return Some((size, hasher.finalize()?));
    }

    let chunk_bytes = double_buffer_chunk_bytes
        .max(1)
        .next_multiple_of(DIGEST_IO_ALIGN);
    let (full_tx, full_rx) = std::sync::mpsc::sync_channel::<(AlignedDigestBuf, usize)>(2);
    let (empty_tx, empty_rx) = std::sync::mpsc::sync_channel::<AlignedDigestBuf>(2);
    empty_tx.send(AlignedDigestBuf::new(chunk_bytes)?).ok()?;
    empty_tx.send(AlignedDigestBuf::new(chunk_bytes)?).ok()?;

    let reader_ok = std::thread::scope(|scope| {
        let reader = scope.spawn(move || -> bool {
            let mut total_read = 0u64;
            while let Ok(mut buf) = empty_rx.recv() {
                #[cfg(unix)]
                let n = match read_aligned_chunk(&file, total_read, &mut buf) {
                    Ok(n) => n,
                    Err(_) => return false,
                };
                #[cfg(not(unix))]
                let n = match read_aligned_chunk(&mut file, total_read, &mut buf) {
                    Ok(n) => n,
                    Err(_) => return false,
                };
                if n == 0 {
                    return total_read == size;
                }
                let Some(next_total) = total_read.checked_add(n as u64) else {
                    return false;
                };
                total_read = next_total;
                if total_read > size {
                    return false;
                }
                let hit_eof = n < buf.len && total_read == size;
                if full_tx.send((buf, n)).is_err() {
                    return false;
                }
                if hit_eof {
                    return true;
                }
            }
            false
        });

        for (buf, filled) in full_rx {
            hasher.update(&buf.as_slice()[..filled]);
            let _ = empty_tx.send(buf);
        }
        drop(empty_tx);
        reader.join().unwrap_or(false)
    });

    if !reader_ok {
        return None;
    }
    Some((size, hasher.finalize()?))
}

/// The dashboard download manifest's trusted fields: the pinned commit
/// `revision`, the source `repo`, and the `files` the snapshot contains.
struct DownloadManifest {
    repo: Option<String>,
    revision: String,
    files: Vec<String>,
}

impl DownloadManifest {
    /// True when the manifest lists every on-disk shard, so its immutable
    /// repo+revision fully pins those exact bytes. Coverage is decided by raw
    /// string equality: on-disk shards are top-level basenames, so only a
    /// byte-for-byte equal manifest entry names the same repo-relative file. A
    /// directory prefix, absolute path, or trailing slash/dot is a DIFFERENT or
    /// malformed entry and never covers a bare basename.
    fn covers_all_shards(&self, shard_names: &[String]) -> bool {
        shard_names.iter().all(|shard| {
            // Raw equality, NOT path normalization: `Path::components()` would
            // fold `x/`, `x/.`, `x//` back to `x` and wrongly report coverage.
            self.files.iter().any(|file| file == shard)
        })
    }

    /// Immutable identity bytes: `repo\0revision`. Excludes the manifest's
    /// `completedAt` timestamp so re-downloading the SAME snapshot does not
    /// shift the fingerprint.
    fn identity_bytes(&self) -> Vec<u8> {
        let mut identity = Vec::new();
        if let Some(repo) = &self.repo {
            identity.extend_from_slice(repo.as_bytes());
        }
        identity.push(0);
        identity.extend_from_slice(self.revision.as_bytes());
        identity
    }
}

/// Parse the download marker. `None` when the marker is absent, unparseable,
/// or missing the required `revision` — it is trusted provenance only when
/// fully formed; otherwise the full-digest fallback establishes identity.
fn read_download_manifest(dir: &Path) -> Option<DownloadManifest> {
    let bytes = std::fs::read(dir.join(DOWNLOAD_COMPLETE_MARKER)).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let revision = value.get("revision")?.as_str()?.to_string();
    // A cold-tier identity is only trustworthy if the revision is an immutable
    // commit sha; a mutable ref (e.g. "main") could point at different weights
    // across downloads. Reject anything but 40 hex chars -> full digest fallback.
    if revision.len() != 40 || !revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let repo = value
        .get("repo")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let files = value
        .get("files")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    Some(DownloadManifest {
        repo,
        revision,
        files,
    })
}

/// Snapshot of the process-wide SSD cold tier for paged prefix blocks.
/// Counters are cumulative since the tier was opened; all numeric values
/// are returned as `f64` to avoid BigInt round-trips in JS.
#[napi(object, js_name = "ColdCacheStats")]
#[derive(Clone, Debug, Default)]
pub struct ColdCacheStatsJs {
    /// `false` until the tier is first opened by inference, or when opening
    /// failed (fail-open: inference then runs without persistence).
    pub enabled: bool,
    /// Cache root directory (empty while disabled).
    pub root: String,
    /// Disk quota in bytes.
    pub quota_bytes: f64,
    /// Blocks restored from disk after validation.
    pub hits: f64,
    /// Lookups that found no usable block (includes corrupt entries).
    pub misses: f64,
    /// Objects accepted onto the background write queue — K/V blocks and
    /// family state sidecars alike, since both take a slot in the same queue.
    /// `coldSidecarEnqueued` counts a subset of this; never sum them.
    pub enqueued: f64,
    /// Writes REFUSED at admission because the bounded queue was full. Same
    /// object scope as `enqueued`. Disjoint from `writeErrors`, which counts
    /// accepted writes that then failed to land — never sum the two into one
    /// "lost writes" number.
    pub queue_drops: f64,
    /// Bytes that LANDED, credited after the payload sync, the commit rename
    /// and the directory fsync all succeeded. Not an enqueue-time estimate:
    /// a failed write credits nothing here and one `writeErrors` instead.
    pub bytes_written: f64,
    /// Total bytes read back on validated hits.
    pub bytes_restored: f64,
    /// Entries evicted to respect the quota / free-space reserve.
    pub evictions: f64,
    /// Entries that failed checksum/identity validation and were removed.
    pub corruptions: f64,
    /// Writes the queue accepted that never reached disk — a read-only, full
    /// or unmounted cache root, a failed rename, a failed fsync. The writer is
    /// fail-open and reports the error to nobody, so without this a cache that
    /// stores nothing at all still looks perfectly healthy.
    pub write_errors: f64,
    /// Restores refused before any block was looked up. Neither a hit nor a
    /// miss — so a refused restore reads as `0/0`, exactly like a turn that
    /// never consulted the tier.
    pub restore_declines: f64,
}

/// Return a snapshot of the process-wide cold tier. Read-only: never opens
/// the tier itself, so it reports `enabled: false` until inference first
/// initializes the tier.
///
/// The source snapshot is DESTRUCTURED rather than field-accessed, so a
/// counter added to `ColdCacheStats` and forgotten here fails to compile.
/// The failure this guards is silent and has already happened twice: a native
/// counter that never reaches this struct reaches no JS consumer either, and
/// nothing downstream can tell "the counter is zero" from "the counter was
/// never carried across".
#[napi]
pub fn cold_cache_stats() -> ColdCacheStatsJs {
    match GLOBAL.get().and_then(|slot| slot.clone()) {
        Some(manager) => {
            let mlx_paged_attn::ColdCacheStats {
                hits,
                misses,
                enqueued,
                queue_drops,
                bytes_written,
                bytes_restored,
                evictions,
                corruptions,
                write_errors,
                restore_declines,
            } = manager.stats();
            ColdCacheStatsJs {
                enabled: true,
                root: manager.root().display().to_string(),
                quota_bytes: manager.quota_bytes() as f64,
                hits: hits as f64,
                misses: misses as f64,
                enqueued: enqueued as f64,
                queue_drops: queue_drops as f64,
                bytes_written: bytes_written as f64,
                bytes_restored: bytes_restored as f64,
                evictions: evictions as f64,
                corruptions: corruptions as f64,
                write_errors: write_errors as f64,
                restore_declines: restore_declines as f64,
            }
        }
        None => ColdCacheStatsJs::default(),
    }
}

/// Snapshot of [`ColdSidecarTelemetry`] for JS. Counters are cumulative since
/// process start; all values are `f64` to avoid BigInt round-trips.
///
/// Separate from [`ColdCacheStatsJs`] because this one isolates SIDECARS — the
/// recurrent and sliding-window state that lives outside the pool — while that
/// one is scoped to the write queue as a whole. Both structs carry an
/// `enqueued` and a `queue_drops`, and they are NOT disjoint: a sidecar
/// admission bumps both, so these are a subset of those and summing them
/// double-counts. The JS side keeps them apart by prefix (`coldEnqueued` vs
/// `coldSidecarEnqueued`); read the sidecar pair when you need "did the family
/// state persist?", the block pair when you need "is the writer keeping up?".
#[napi(object, js_name = "ColdSidecarStats")]
#[derive(Clone, Debug, Default)]
pub struct ColdSidecarStatsJs {
    /// Turns that reached a family's sidecar capture at all. Every other
    /// counter here is a sub-count of this one, so `captureReached == 0`
    /// separates "the finalize path never calls the capture" from "the capture
    /// ran and declined".
    pub capture_reached: f64,
    /// Turns whose persisted K/V chain covered no whole block, so there was no
    /// prefix to anchor recurrent state under.
    pub chain_empty: f64,
    /// Turns whose chain covered blocks but where no retained checkpoint sat at
    /// or below its reach.
    pub boundary_skips: f64,
    /// Turns that selected a boundary already on disk — nothing written, and
    /// nothing needed to be. The steady state of a repeated prompt, and the
    /// only thing that tells a healthy run from a collapsed ladder.
    pub already_persisted: f64,
    /// Sidecars handed to the bounded writer queue.
    pub enqueued: f64,
    /// Sidecars the bounded writer queue refused because it was full.
    pub queue_drops: f64,
    /// Restored sidecars a family actually INSTALLED as its live per-turn
    /// state. The one read-side counter, and the only signal that separates
    /// "restored and used" from "restored and silently re-derived by a full
    /// O(prefix) replay" — every other counter, and text parity itself, is
    /// satisfied by the replay.
    pub installed: f64,
}

/// Return the process-wide sidecar counters. Unlike [`cold_cache_stats`] this
/// never consults the tier at all, so it is valid before any inference has run
/// and reports honestly even when the tier failed to open.
///
/// The plain-Rust [`cold_sidecar_telemetry`] stays as it is: the parity harness
/// and the in-crate tests destructure `ColdSidecarTelemetry`, and a napi
/// `#[napi(object)]` return type cannot serve both.
#[napi]
pub fn cold_sidecar_stats() -> ColdSidecarStatsJs {
    // Destructured for the same reason [`cold_cache_stats`] is: a counter
    // added to the telemetry and forgotten here must not compile.
    let ColdSidecarTelemetry {
        capture_reached,
        chain_empty,
        boundary_skips,
        already_persisted,
        enqueued,
        queue_drops,
        installed,
    } = cold_sidecar_telemetry();
    ColdSidecarStatsJs {
        capture_reached: capture_reached as f64,
        chain_empty: chain_empty as f64,
        boundary_skips: boundary_skips as f64,
        already_persisted: already_persisted as f64,
        enqueued: enqueued as f64,
        queue_drops: queue_drops as f64,
        installed: installed as f64,
    }
}

/// Flush every accepted cold-tier block to disk, blocking until the
/// background writer has fsync+renamed each write enqueued before this call,
/// or `timeout_ms` elapses. Returns `true` when the drain completed — or when
/// the tier was never opened (nothing to flush) — and `false` on timeout.
///
/// Called from the host's close after every loaded model's own cache closed,
/// so the other families' just-persisted prefix blocks reach the drive before
/// the process exits, rather than being abandoned in the write queue.
///
/// The payload flush is `fsync(2)`, not `F_FULLFSYNC`: a drained block
/// survives process death and kernel panic, but a sudden power loss can leave
/// it torn. Torn objects fail the payload checksum on the next read and are
/// pruned as a miss, so the cost is a recomputed prefix, never wrong state.
#[napi]
pub fn cold_cache_drain(timeout_ms: u32) -> bool {
    match GLOBAL.get().and_then(|slot| slot.clone()) {
        Some(manager) => manager.drain(std::time::Duration::from_millis(timeout_ms as u64)),
        None => true,
    }
}

/// Removes the temporary SSD caches a crashed process left in the temp
/// directory: every published one whose lock nobody holds. Returns how many
/// went.
#[napi]
pub fn sweep_cache_leftovers() -> u32 {
    let removed = crate::disk_tier::sweep_temp_leftovers(&std::env::temp_dir());
    u32::try_from(removed).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mlx_paged_attn::ColdGroup;

    use super::*;

    fn unique_tmp(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("mlx-{tag}-{}-{n}-{nanos}", std::process::id()))
    }

    #[test]
    fn checkpoint_load_guard_tracks_the_full_snapshot_bracket() {
        let stable = unique_tmp("checkpoint-guard-stable");
        std::fs::create_dir_all(&stable).unwrap();
        std::fs::write(stable.join("model.safetensors"), b"one").unwrap();
        let mut guard = CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&stable), true);
        guard.record_read();
        assert!(guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&stable);

        let omitted = unique_tmp("checkpoint-guard-omitted");
        std::fs::create_dir_all(&omitted).unwrap();
        std::fs::write(omitted.join("model.safetensors"), b"one").unwrap();
        let guard = CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&omitted), true);
        assert!(!guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&omitted);

        let before_changed = unique_tmp("checkpoint-guard-before-changed");
        std::fs::create_dir_all(&before_changed).unwrap();
        let shard = before_changed.join("model.safetensors");
        std::fs::write(&shard, b"one").unwrap();
        let mut guard =
            CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&before_changed), true);
        std::fs::write(&shard, b"different-length").unwrap();
        guard.record_read();
        assert!(!guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&before_changed);

        let after_changed = unique_tmp("checkpoint-guard-after-changed");
        std::fs::create_dir_all(&after_changed).unwrap();
        let shard = after_changed.join("model.safetensors");
        std::fs::write(&shard, b"one").unwrap();
        let mut guard =
            CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&after_changed), true);
        guard.record_read();
        std::fs::write(&shard, b"different-length").unwrap();
        assert!(!guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&after_changed);

        let missing = unique_tmp("checkpoint-guard-missing");
        let _ = std::fs::remove_dir_all(&missing);
        let mut guard = CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&missing), true);
        guard.record_read();
        assert!(!guard.stable_after_fingerprint());

        let disabled = unique_tmp("checkpoint-guard-disabled");
        let mut guard = CheckpointLoadGuard::before_read(CheckpointFiles::Dir(&disabled), false);
        std::fs::create_dir_all(&disabled).unwrap();
        std::fs::write(disabled.join("model.safetensors"), b"one").unwrap();
        guard.record_read();
        assert!(!guard.stable_after_fingerprint());
        let _ = std::fs::remove_dir_all(&disabled);
    }

    fn geometry() -> ColdTierGeometry {
        ColdTierGeometry {
            block_size: 16,
            num_layers: 24,
            num_kv_heads: 2,
            head_size: 128,
            cache_dtype: "BFloat16".to_string(),
        }
    }

    /// Write a minimal but well-formed safetensors file: the 8-byte LE header
    /// length prefix, the JSON header, then the raw data payload.
    fn write_safetensors(path: &Path, header: &str, data: &[u8]) {
        let header_bytes = header.as_bytes();
        let mut bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_bytes);
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    /// Shared header: two finetunes of the same base carry the identical
    /// tensor layout (names/shapes/offsets), so their headers and total byte
    /// sizes match — only the weight bytes differ.
    const SHARED_HEADER: &str = r#"{"w":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]}}"#;

    /// A witness standing in for a real `materialize_weights` pass. Its counts
    /// only have to be non-zero: `build_model_fingerprint` refuses a witness
    /// that materialized nothing, and every identity test here is about the
    /// shard bytes, not the pass size.
    fn materialized() -> WeightsResident {
        WeightsResident::for_test(1, 4096)
    }

    fn restored_sidecar(layout: ColdSidecarLayout) -> ColdSidecar {
        let fingerprint = ColdCacheFingerprint::from_components([b"aux-install".as_slice()]);
        let key = mlx_paged_attn::ColdCacheKey::chain(
            layout.group,
            fingerprint,
            None,
            &[1, 2, 3, 4],
            &[],
            0,
            0,
        );
        let tensor_count = layout.tensor_count().unwrap_or(0);
        let bytes_per_tensor = layout.bytes_per_tensor;
        ColdSidecar {
            key,
            fingerprint,
            layout,
            tensors: vec![vec![0xA5; bytes_per_tensor]; tensor_count],
        }
    }

    #[test]
    fn cold_sidecar_transaction_validates_once_and_commits_only_after_seating() {
        let _guard = sidecar_counter_test_lock();
        let layout = ColdSidecarLayout {
            group: ColdGroup::ConvState,
            boundary_tokens: 32,
            num_layers: 2,
            tensors_per_layer: 2,
            dtype: "BFloat16".to_string(),
            dims: vec![2, 4],
            bytes_per_tensor: 16,
        };
        let before = cold_sidecar_telemetry();
        let mut seated = false;
        let installed = try_install_cold_sidecar(
            Some(restored_sidecar(layout.clone())),
            &layout,
            |tensors, boundary| {
                assert_eq!(boundary, 32);
                assert_eq!(tensors.len(), 4);
                assert_eq!(
                    cold_sidecar_telemetry().installed,
                    before.installed,
                    "the transaction must not commit before the family seats state"
                );
                seated = true;
                Ok::<_, napi::Error>(Some(boundary))
            },
        )
        .expect("matching restored sidecar");
        assert!(seated);
        assert_eq!(installed, Some(32));
        assert_eq!(cold_sidecar_telemetry().installed, before.installed + 1);

        let mut wrong_layout = layout.clone();
        wrong_layout.dims = vec![4, 2];
        let mut rejected_callback_ran = false;
        assert!(
            try_install_cold_sidecar(
                Some(restored_sidecar(layout.clone())),
                &wrong_layout,
                |_tensors, _boundary| {
                    rejected_callback_ran = true;
                    Ok::<_, napi::Error>(Some(()))
                },
            )
            .expect("layout mismatch is a cache miss")
            .is_none(),
            "loaded-model geometry mismatch must fail closed"
        );
        assert!(!rejected_callback_ran);
        let mut wrong_group = layout.clone();
        wrong_group.group = ColdGroup::SlidingWindow;
        assert!(
            try_install_cold_sidecar(
                Some(restored_sidecar(layout.clone())),
                &wrong_group,
                |_tensors, _boundary| Ok::<_, napi::Error>(Some(())),
            )
            .expect("group mismatch is a cache miss")
            .is_none(),
            "a payload from another auxiliary group must fail closed"
        );
        let mut wrong_boundary = layout.clone();
        wrong_boundary.boundary_tokens = 16;
        assert!(
            try_install_cold_sidecar(
                Some(restored_sidecar(layout.clone())),
                &wrong_boundary,
                |_tensors, _boundary| Ok::<_, napi::Error>(Some(())),
            )
            .expect("boundary mismatch is a cache miss")
            .is_none(),
            "a payload at another token boundary must fail closed"
        );
        let decode_error = try_install_cold_sidecar(
            Some(restored_sidecar(layout.clone())),
            &layout,
            |_tensors, _boundary| Err::<Option<()>, _>(napi::Error::from_reason("decode failed")),
        )
        .expect_err("family decode error must escape the transaction");
        assert_eq!(decode_error.reason, "decode failed");
        let declined = try_install_cold_sidecar(
            Some(restored_sidecar(layout.clone())),
            &layout,
            |_tensors, _boundary| Ok::<_, napi::Error>(None::<()>),
        )
        .expect("family decline is a cache miss");
        assert!(declined.is_none());
        assert_eq!(
            cold_sidecar_telemetry().installed,
            before.installed + 1,
            "rejected, failed, and declined payloads must not advance telemetry"
        );
    }

    fn build(dir: &Path) -> Option<ColdCacheFingerprint> {
        build_with_witness(dir, &materialized())
    }

    fn build_with_witness(dir: &Path, weights: &WeightsResident) -> Option<ColdCacheFingerprint> {
        let config = br#"{"model_type":"qwen3","hidden_size":1024}"#;
        build_model_fingerprint(
            "qwen3",
            CheckpointFiles::Dir(dir),
            Some(config),
            &geometry(),
            weights,
        )
    }

    /// Pin a shard file's modification time. The cheap manifest path now folds
    /// mtime into the fingerprint, so tests that assert cross-dir EQUALITY of
    /// the cheap path must equalize the shard mtime across the two dirs.
    fn set_shard_mtime(path: &Path, time: std::time::SystemTime) {
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(time)
            .unwrap();
    }

    #[test]
    fn cold_restore_allowlist_covers_gated_families_only() {
        // Dense: the pool holds the whole prefix.
        assert!(cold_restore_supported("qwen3"));
        // Gemma4 restores full and sliding groups at one exact boundary.
        assert!(cold_restore_supported("gemma4"));
        assert!(resolve_persist_cold("gemma4", Some("1"), Some(true)));
        assert!(cold_restore_supported("muse_glimmer"));
        assert!(resolve_persist_cold("muse_glimmer", Some("1"), Some(true)));
        // A DFlash2 load keeps its cold KV only under a state object of its
        // own tier (`crate::disk_tier`), never the process tier.
        assert!(!cold_restore_supported("qwen3_5"));
        assert!(!cold_restore_supported("qwen3_5_moe"));
        // LFM2 dense and MoE share the same exact-boundary ShortConv codec.
        assert!(cold_restore_supported("lfm2"));
        assert!(cold_restore_supported("lfm2_moe"));
        // Unknown spellings still fail closed.
        for family in [
            // Fails closed on anything unrecognized, including near-misses.
            "Qwen3",
            "qwen3 ",
            "qwen3_dense",
            "Qwen3_5",
            "qwen3_5 ",
            "Gemma4",
            "gemma4_text",
            "Muse_Glimmer",
            "muse_glimmer_text",
            "",
        ] {
            assert!(
                !cold_restore_supported(family),
                "{family:?} must not be cold-restorable"
            );
        }
        // The napi surface a TypeScript test compares against must expose the
        // same list, not a superset.
        assert_eq!(
            cold_restore_families(),
            vec![
                "qwen3".to_string(),
                "gemma4".to_string(),
                "muse_glimmer".to_string(),
                "lfm2".to_string(),
                "lfm2_moe".to_string()
            ]
        );
    }

    /// A default `mlx serve` / `mlx agent` / desktop host writes
    /// `MLX_PERSIST_PAGED_CACHE=1` and `--no-persist-cache` writes `0`; a
    /// load with no config of its own follows it for every family here.
    #[test]
    fn host_switch_reaches_every_cold_family() {
        for family in cold_restore_families() {
            assert!(resolve_persist_cold(&family, Some("1"), None), "{family}");
            assert!(!resolve_persist_cold(&family, Some("0"), None), "{family}");
            assert!(!resolve_persist_cold(&family, None, None), "{family}");
        }
    }

    #[test]
    fn fingerprint_binds_to_full_content_beyond_sampled_windows() {
        // Regression for the sampling gap the round-1 fix left open: identical
        // config, identical shard filename, identical shard SIZE, and bytes
        // that match inside the old head/middle/tail 256 KiB windows — they
        // differ ONLY at an offset BETWEEN the windows. Fixed-window sampling
        // returned EQUAL here (silent cross-model KV restore); a full content
        // digest must return DIFFERENT. Data region is 2 MiB so the three
        // 256 KiB windows leave uncovered gaps; the mutated offset (500_000)
        // sits in the first gap `[256 KiB, ~896 KiB)`.
        const DATA_LEN: usize = 2 * 1024 * 1024;
        const GAP_OFFSET: usize = 500_000;
        let base = unique_tmp("cold-fp-gap");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let mut data_a = vec![0u8; DATA_LEN];
        let mut data_b = vec![0u8; DATA_LEN];
        // Mutate ONE byte deep in the sampling gap; everything the old windows
        // covered (first/middle/last 256 KiB) stays byte-identical.
        data_a[GAP_OFFSET] = 0x11;
        data_b[GAP_OFFSET] = 0x22;
        write_safetensors(&dir_a.join("model.safetensors"), SHARED_HEADER, &data_a);
        write_safetensors(&dir_b.join("model.safetensors"), SHARED_HEADER, &data_b);

        let size_a = std::fs::metadata(dir_a.join("model.safetensors"))
            .unwrap()
            .len();
        let size_b = std::fs::metadata(dir_b.join("model.safetensors"))
            .unwrap()
            .len();
        assert_eq!(size_a, size_b, "test fixture must keep shard sizes equal");

        let fp_a = build(&dir_a).expect("fingerprint a");
        let fp_b = build(&dir_b).expect("fingerprint b");
        assert_ne!(
            fp_a, fp_b,
            "a byte differing only OUTSIDE the sampled windows must still split the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Reference legacy shard digest computed directly with `sha2::Sha256` over
    /// `b"mlx-node:cold-shard-full:v1\0" || size.to_le_bytes() || file_bytes`.
    fn legacy_shard_digest_ref(path: &Path) -> (u64, [u8; 32]) {
        let bytes = std::fs::read(path).expect("read shard for legacy reference digest");
        let size = bytes.len() as u64;
        let mut hasher = Sha256::new();
        hasher.update(b"mlx-node:cold-shard-full:v1\0");
        hasher.update(size.to_le_bytes());
        hasher.update(&bytes);
        (size, hasher.finalize().into())
    }

    #[test]
    fn full_shard_digest_matches_legacy_sha256_for_small_and_double_buffered_shards() {
        const THRESHOLD: u64 = 64 * 1024;
        const CHUNK: usize = 32 * 1024;

        let base = unique_tmp("cold-fp-legacy-parity");
        std::fs::create_dir_all(&base).unwrap();

        // 1. Small shard (single-threaded path <= threshold).
        let small = base.join("small.safetensors");
        let small_data: Vec<u8> = (0..16_384usize)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        write_safetensors(&small, SHARED_HEADER, &small_data);
        assert_eq!(
            full_shard_digest(&small).expect("small digest"),
            legacy_shard_digest_ref(&small),
            "small shard digest must be bit-for-bit identical to legacy SHA-256"
        );

        // 2. Double-buffered path on both exact chunk-multiple and non-multiple lengths.
        for (name, len) in [
            ("exact.safetensors", 256 * 1024usize),
            ("odd.safetensors", 256 * 1024 + 77),
        ] {
            let path = base.join(name);
            let data: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(17) ^ (i >> 8)) as u8)
                .collect();
            let header =
                format!(r#"{{"w":{{"dtype":"U8","shape":[{len}],"data_offsets":[0,{len}]}}}}"#);
            write_safetensors(&path, &header, &data);
            let expected = legacy_shard_digest_ref(&path);
            let actual = full_shard_digest_with_params(&path, THRESHOLD, CHUNK).expect(name);
            assert_eq!(
                actual, expected,
                "double-buffered digest ({name}) must be bit-for-bit identical to legacy SHA-256"
            );
        }

        // 3. Real >16 MiB shard exercising production double-buffered path + 1-byte mutations.
        const DATA_LEN: usize = 17 * 1024 * 1024;
        let large = base.join("large.safetensors");
        let header = r#"{"w":{"dtype":"U8","shape":[17825792],"data_offsets":[0,17825792]}}"#;
        let pinned_mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let mut data = vec![0x42u8; DATA_LEN];
        write_safetensors(&large, header, &data);
        set_shard_mtime(&large, pinned_mtime);
        let orig_len = std::fs::metadata(&large).unwrap().len();
        assert!(
            orig_len > DOUBLE_BUFFER_THRESHOLD_BYTES,
            "fixture must exceed DOUBLE_BUFFER_THRESHOLD_BYTES ({orig_len} <= {DOUBLE_BUFFER_THRESHOLD_BYTES})"
        );
        let dig_orig = full_shard_digest(&large).expect("original >16 MiB digest");
        assert_eq!(
            dig_orig,
            legacy_shard_digest_ref(&large),
            ">16 MiB shard digest must be bit-for-bit identical to legacy SHA-256"
        );

        // Mutate 1 byte mid-file and restore exact mtime.
        let mid_offset = 8 * 1024 * 1024 + 12345;
        data[mid_offset] ^= 0x01;
        write_safetensors(&large, header, &data);
        set_shard_mtime(&large, pinned_mtime);
        assert_eq!(std::fs::metadata(&large).unwrap().len(), orig_len);
        let dig_mid = full_shard_digest(&large).expect("mutated mid-file digest");
        assert_ne!(
            dig_orig, dig_mid,
            "mutating 1 mid-file byte in a >16 MiB shard with identical size/header/mtime must split digest"
        );
        assert_eq!(dig_mid, legacy_shard_digest_ref(&large));

        // Restore mid byte and mutate 1 byte past 16 MiB, restoring exact mtime.
        data[mid_offset] ^= 0x01;
        let tail_offset = 16 * 1024 * 1024 + 4096;
        data[tail_offset] ^= 0x80;
        write_safetensors(&large, header, &data);
        set_shard_mtime(&large, pinned_mtime);
        assert_eq!(std::fs::metadata(&large).unwrap().len(), orig_len);
        let dig_tail = full_shard_digest(&large).expect("mutated >16 MiB tail digest");
        assert_ne!(
            dig_orig, dig_tail,
            "mutating 1 byte past 16 MiB with identical size/header/mtime must split digest"
        );
        assert_eq!(dig_tail, legacy_shard_digest_ref(&large));

        // Missing file fails safe to None.
        assert!(full_shard_digest(&base.join("missing.safetensors")).is_none());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn full_shard_digest_zero_ubc_mincore_single_and_double_buffered() {
        use std::os::unix::io::AsRawFd;

        fn count_resident_pages(path: &Path) -> (usize, usize) {
            let file = File::open(path).expect("open for mincore");
            let file_len = file.metadata().expect("metadata").len() as usize;
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let n_pages = file_len.div_ceil(page_size);
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    file_len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED, "mmap failed");
            let mut vec = vec![0u8; n_pages];
            let rc = unsafe { libc::mincore(ptr, file_len, vec.as_mut_ptr() as *mut libc::c_char) };
            assert_eq!(rc, 0, "mincore failed");
            unsafe {
                libc::munmap(ptr, file_len);
            }
            (vec.iter().filter(|&&b| (b & 1) != 0).count(), n_pages)
        }

        fn write_clean_aligned_file(path: &Path, total_bytes: usize, seed: u8) -> [u8; 32] {
            assert_eq!(total_bytes % DIGEST_IO_ALIGN, 0);
            let file = std::fs::OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(path)
                .expect("create clean shard");
            let fd = file.as_raw_fd();
            unsafe {
                assert_eq!(libc::fcntl(fd, libc::F_NOCACHE, 1), 0);
                let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
            }
            let mut hasher = sha2::Sha256::new();
            hasher.update(b"mlx-node:cold-shard-full:v1\0");
            hasher.update(&(total_bytes as u64).to_le_bytes());

            let mut chunk = AlignedDigestBuf::new(1024 * 1024).unwrap();
            let mut written = 0usize;
            while written < total_bytes {
                let take = (total_bytes - written).min(chunk.len);
                for (i, byte) in chunk.as_mut_slice()[..take].iter_mut().enumerate() {
                    *byte = ((written + i).wrapping_mul(31) as u8) ^ seed;
                }
                hasher.update(&chunk.as_slice()[..take]);
                let mut off = 0usize;
                while off < take {
                    let n = unsafe {
                        libc::pwrite(
                            fd,
                            chunk.as_slice().as_ptr().add(off) as *const libc::c_void,
                            take - off,
                            (written + off) as libc::off_t,
                        )
                    };
                    assert!(n > 0, "pwrite failed");
                    off += n as usize;
                }
                written += take;
            }
            file.sync_all().expect("sync_all");
            hasher.finalize().into()
        }

        let base = unique_tmp("cold-fp-nocache-mincore");
        std::fs::create_dir_all(&base).unwrap();

        // 1. Single-buffer path (2 MiB <= 16 MiB threshold).
        let small_path = base.join("small.safetensors");
        let small_expected = write_clean_aligned_file(&small_path, 2 * 1024 * 1024, 0x3A);
        let (pre_small, small_pages) = count_resident_pages(&small_path);
        assert_eq!(
            pre_small, 0,
            "small fixture must start with 0 resident pages"
        );
        let (sz_s, dig_s) = full_shard_digest(&small_path).expect("small digest");
        assert_eq!(sz_s, 2 * 1024 * 1024);
        assert_eq!(dig_s, small_expected);
        let (post_small, _) = count_resident_pages(&small_path);
        assert_eq!(
            post_small, 0,
            "single-buffer full_shard_digest must leave 0/{small_pages} pages in UBC (got {post_small})"
        );

        // 2. Double-buffer ping-pong path (20 MiB > 16 MiB threshold).
        let large_path = base.join("large.safetensors");
        let large_expected = write_clean_aligned_file(&large_path, 20 * 1024 * 1024, 0x7C);
        let (pre_large, large_pages) = count_resident_pages(&large_path);
        assert_eq!(
            pre_large, 0,
            "large fixture must start with 0 resident pages"
        );
        let (sz_l, dig_l) = full_shard_digest(&large_path).expect("large digest");
        assert_eq!(sz_l, 20 * 1024 * 1024);
        assert_eq!(dig_l, large_expected);
        let (post_large, _) = count_resident_pages(&large_path);
        assert_eq!(
            post_large, 0,
            "double-buffered full_shard_digest must leave 0/{large_pages} pages in UBC (got {post_large})"
        );

        // 3. Positive control: normal cached read of small_path MUST populate UBC.
        let ctrl_expected = legacy_shard_digest_ref(&small_path);
        assert_eq!(ctrl_expected, (2 * 1024 * 1024, small_expected));
        let (post_ctrl, _) = count_resident_pages(&small_path);
        assert!(
            post_ctrl > 0,
            "positive control cached read must populate UBC (got 0/{small_pages})"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn fingerprint_preserves_legacy_cache_identity_for_large_local_checkpoint() {
        // Prove zero cache invalidation across upgrade for unchanged local checkpoints
        // (>16 MiB shard without a download manifest): `build_model_fingerprint` must
        // reproduce the exact legacy `ColdCacheFingerprint` built with `sha2::Sha256`.
        const DATA_LEN: usize = 17 * 1024 * 1024;
        let dir = unique_tmp("cold-fp-legacy-upgrade");
        std::fs::create_dir_all(&dir).unwrap();
        let shard_name = "model.safetensors";
        let shard_path = dir.join(shard_name);
        let header = r#"{"w":{"dtype":"U8","shape":[17825792],"data_offsets":[0,17825792]}}"#;
        let data = vec![0x5Au8; DATA_LEN];
        write_safetensors(&shard_path, header, &data);

        let (size, legacy_digest) = legacy_shard_digest_ref(&shard_path);
        let config = br#"{"model_type":"qwen3","hidden_size":1024}"#;
        let geom = geometry();
        let legacy_components: Vec<Vec<u8>> = vec![
            b"qwen3".to_vec(),
            config.to_vec(),
            b"cold-identity:full-digest:v1\0".to_vec(),
            shard_name.as_bytes().to_vec(),
            size.to_le_bytes().to_vec(),
            legacy_digest.to_vec(),
            geom.block_size.to_le_bytes().to_vec(),
            geom.num_layers.to_le_bytes().to_vec(),
            geom.num_kv_heads.to_le_bytes().to_vec(),
            geom.head_size.to_le_bytes().to_vec(),
            geom.cache_dtype.clone().into_bytes(),
        ];
        let legacy_fp =
            ColdCacheFingerprint::from_components(legacy_components.iter().map(Vec::as_slice));

        let actual_fp = build(&dir).expect("current fingerprint for >16 MiB checkpoint");
        assert_eq!(
            actual_fp, legacy_fp,
            "upgraded fingerprint must match legacy cold-shard-full:v1 identity bit-for-bit"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shard_parallel_dir_identity_matches_sequential_legacy_fingerprint() {
        let dir = unique_tmp("cold-fp-multi-shard");
        std::fs::create_dir_all(&dir).unwrap();

        // Create 4 shards out of sorted order with distinct sizes and contents.
        let shards = [
            ("model-00003-of-00004.safetensors", 32 * 1024usize, 0x33u8),
            ("model-00001-of-00004.safetensors", 16 * 1024usize, 0x11u8),
            ("model-00004-of-00004.safetensors", 48 * 1024usize, 0x44u8),
            ("model-00002-of-00004.safetensors", 24 * 1024usize, 0x22u8),
        ];
        for (name, len, fill) in shards {
            let header =
                format!(r#"{{"w":{{"dtype":"U8","shape":[{len}],"data_offsets":[0,{len}]}}}}"#);
            write_safetensors(&dir.join(name), &header, &vec![fill; len]);
        }

        // Compute the sequential legacy fingerprint in sorted shard-name order.
        let mut sorted_names: Vec<&str> = shards.iter().map(|(n, _, _)| *n).collect();
        sorted_names.sort();
        let config = br#"{"model_type":"qwen3","hidden_size":1024}"#;
        let geom = geometry();
        let mut expected_components: Vec<Vec<u8>> = vec![
            b"qwen3".to_vec(),
            config.to_vec(),
            b"cold-identity:full-digest:v1\0".to_vec(),
        ];
        for name in &sorted_names {
            let (size, digest) = legacy_shard_digest_ref(&dir.join(name));
            expected_components.push(name.as_bytes().to_vec());
            expected_components.push(size.to_le_bytes().to_vec());
            expected_components.push(digest.to_vec());
        }
        expected_components.push(geom.block_size.to_le_bytes().to_vec());
        expected_components.push(geom.num_layers.to_le_bytes().to_vec());
        expected_components.push(geom.num_kv_heads.to_le_bytes().to_vec());
        expected_components.push(geom.head_size.to_le_bytes().to_vec());
        expected_components.push(geom.cache_dtype.clone().into_bytes());
        let expected_fp =
            ColdCacheFingerprint::from_components(expected_components.iter().map(Vec::as_slice));

        let actual_fp = build(&dir).expect("parallel multi-shard fingerprint");
        assert_eq!(
            actual_fp, expected_fp,
            "parallel multi-shard push_dir_identity must match sequential legacy fingerprint exactly"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_sha256_matches_sha2_reference_and_reports_throughput() {
        // Verify empty, small, and chunked inputs match `sha2::Sha256` exactly.
        for sample in [&[][..], b"a", b"mlx-node:cold-shard-full:v1\0hello-world"] {
            let mut streaming = StreamingSha256::new();
            #[cfg(windows)]
            assert!(
                streaming.is_cng(),
                "Windows StreamingSha256 must initialize Win32 CNG provider"
            );
            streaming.update(sample);
            let actual = streaming.finalize().expect("streaming finalize");
            let expected: [u8; 32] = Sha256::digest(sample).into();
            assert_eq!(actual, expected);
        }

        // Verify 64 MiB streaming digest across 4 MiB chunks and measure throughput.
        const BUF_LEN: usize = 64 * 1024 * 1024;
        let data = vec![0xA5u8; BUF_LEN];
        let start = std::time::Instant::now();
        let mut streaming = StreamingSha256::new();
        for chunk in data.chunks(DOUBLE_BUFFER_CHUNK_BYTES) {
            streaming.update(chunk);
        }
        let actual = streaming.finalize().expect("64 MiB streaming finalize");
        let elapsed = start.elapsed();
        let gb_per_sec = (BUF_LEN as f64 / (1024.0 * 1024.0 * 1024.0)) / elapsed.as_secs_f64();
        eprintln!(
            "[bench] StreamingSha256 64 MiB: {:.2} ms ({:.2} GB/s)",
            elapsed.as_secs_f64() * 1000.0,
            gb_per_sec
        );

        let expected: [u8; 32] = Sha256::digest(&data).into();
        assert_eq!(
            actual, expected,
            "64 MiB StreamingSha256 digest must match sha2::Sha256 bit-for-bit"
        );
    }

    #[test]
    fn fingerprint_is_deterministic_for_identical_bytes() {
        let base = unique_tmp("cold-fp-determinism");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[3u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[3u8; 4096],
        );

        let fp_a = build(&dir_a).expect("fingerprint a");
        let fp_b = build(&dir_b).expect("fingerprint b");
        assert_eq!(
            fp_a, fp_b,
            "identical bytes must yield identical fingerprints"
        );
        // Same directory re-read must reproduce the fingerprint (restart
        // determinism — persistence hinges on this).
        assert_eq!(fp_a, build(&dir_a).unwrap());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_shard_disables_persistence() {
        // A shard the full digest cannot read to completion (here a dangling
        // symlink whose `File::open` fails) means a COMPLETE identity cannot be
        // established, so the builder must fail-safe to `None` rather than bind
        // under a partial identity that could collide with another model.
        let dir = unique_tmp("cold-fp-unreadable");
        std::fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(
            dir.join("nonexistent-target"),
            dir.join("model.safetensors"),
        )
        .unwrap();
        assert!(
            build(&dir).is_none(),
            "an unreadable shard must disable persistence, not weaken the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_refuses_a_witness_that_materialized_nothing() {
        // The `WeightsResident` parameter is a compile-time ordering gate: the
        // identity read must run AFTER the loader's lazy `pread` of the shards.
        // A bare ZST gate would be launderable — `materialize_weights(&[])?`
        // above the attach mints a witness while reading nothing — so the
        // witness carries counts and a zero-coverage one is refused here.
        let dir = unique_tmp("cold-fp-empty-witness");
        std::fs::create_dir_all(&dir).unwrap();
        write_safetensors(&dir.join("model.safetensors"), SHARED_HEADER, &[7u8; 4096]);

        assert!(
            build_with_witness(&dir, &materialized()).is_some(),
            "a real materialize pass over this shard must yield a fingerprint"
        );
        assert!(
            build_with_witness(&dir, &WeightsResident::for_test(0, 0)).is_none(),
            "a witness that materialized nothing proves nothing about these shard \
             bytes, so persistence must stay off"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn no_shards_disables_persistence() {
        let dir = unique_tmp("cold-fp-noshards");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        assert!(
            build(&dir).is_none(),
            "a directory with no weight shard has no content to bind"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_revision_discriminates_identical_weights() {
        // Cheap manifest path: markers whose `files` cover the shard, so the
        // immutable repo+revision identifies the bytes without reading them.
        let base = unique_tmp("cold-fp-marker");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Byte-identical weights: without a marker they collide (intended —
        // truly identical checkpoints share persisted KV).
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[5u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[5u8; 4096],
        );
        assert_eq!(build(&dir_a).unwrap(), build(&dir_b).unwrap());

        // A differing pinned revision must split them even though every weight
        // byte matches.
        std::fs::write(
            dir_a.join(DOWNLOAD_COMPLETE_MARKER),
            br#"{"repo":"acme/base","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#,
        )
        .unwrap();
        std::fs::write(
            dir_b.join(DOWNLOAD_COMPLETE_MARKER),
            br#"{"repo":"acme/base","revision":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","files":["config.json","model.safetensors"],"completedAt":"2026-01-02T00:00:00Z"}"#,
        )
        .unwrap();
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "a differing manifest revision must split identical weights"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn manifest_path_uses_provenance_not_weight_bytes() {
        // When the marker covers the shard, the fingerprint is driven by the
        // immutable repo+revision and NOT by the weight bytes. Two dirs with
        // the SAME marker but DIFFERENT shard bytes therefore fingerprint
        // EQUAL — observable proof the cheap path never reads the weights.
        let base = unique_tmp("cold-fp-marker-cheap");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Same size, DIFFERENT bytes — a full digest would split them.
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[1u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[2u8; 4096],
        );
        let marker = br#"{"repo":"acme/base","revision":"deadbeefdeadbeefdeadbeefdeadbeefdeadbeef","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        // Equalize the shard mtime so the ONLY difference is the weight bytes:
        // the cheap path folds in name+size+mtime+provenance, so proving it
        // still fingerprints EQUAL here proves it never read the weight bytes.
        let mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        set_shard_mtime(&dir_a.join("model.safetensors"), mtime);
        set_shard_mtime(&dir_b.join("model.safetensors"), mtime);
        assert_eq!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "the manifest path must bind to repo+revision and skip reading weight bytes"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn manifest_mtime_discriminates_identical_provenance() {
        // Regression guard for the cheap-path mtime binding: two dirs identical
        // in marker (repo+revision), shard filename, shard BYTES, and size, but
        // with DIFFERENT shard mtimes, must fingerprint DIFFERENTLY. An
        // out-of-band in-place rewrite that preserves size still moves mtime, so
        // stale KV can no longer silently cross-restore under an unchanged
        // marker.
        let base = unique_tmp("cold-fp-marker-mtime");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Byte-identical, same size: only the differing mtime can split them.
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[7u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[7u8; 4096],
        );
        let marker = br#"{"repo":"acme/base","revision":"deadbeefdeadbeefdeadbeefdeadbeefdeadbeef","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        set_shard_mtime(
            &dir_a.join("model.safetensors"),
            std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000),
        );
        set_shard_mtime(
            &dir_b.join("model.safetensors"),
            std::time::UNIX_EPOCH + std::time::Duration::from_secs(2_000_000),
        );
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "the cheap path must fold in shard mtime so a same-size in-place rewrite splits the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn incomplete_manifest_falls_back_to_full_digest() {
        // A marker that does NOT list every on-disk shard cannot be trusted to
        // pin the bytes, so the builder falls back to the full digest — which
        // splits differing bytes even under an otherwise identical marker.
        let base = unique_tmp("cold-fp-marker-partial");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[3u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[4u8; 4096],
        );
        // `files` omits the shard -> not covered -> fallback path.
        let marker = br#"{"repo":"acme/base","revision":"cafef00dcafef00dcafef00dcafef00dcafef00d","files":["config.json"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "an incomplete marker must not suppress the full-digest split"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn subdir_manifest_entry_does_not_cover_top_level_shard() {
        // On-disk shards enumerate as top-level basenames. A marker whose
        // `files` list the real weight under a subdir names a DIFFERENT file, so
        // it must NOT cover a distinct top-level shard of the same basename:
        // coverage fails, the builder falls to the full digest, and
        // byte-different top-level shards of equal size fingerprint DIFFERENTLY
        // (no basename-collision cross-model KV restore).
        let base = unique_tmp("cold-fp-subdir");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Same size, DIFFERENT bytes: only the full digest can split them.
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[1u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[2u8; 4096],
        );
        // `files` lists the shard under a subdir -> does not cover the top-level
        // `model.safetensors` -> full-digest fallback.
        let marker = br#"{"repo":"acme/base","revision":"deadbeefdeadbeefdeadbeefdeadbeefdeadbeef","files":["config.json","weights/model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "a subdir-prefixed manifest entry must not cover a distinct top-level shard"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn mutable_revision_marker_is_rejected() {
        // A legacy marker can pin a MUTABLE ref (e.g. "main") that could point
        // at different weights across downloads. `read_download_manifest` must
        // reject any non-40-hex revision, forcing the sound full-digest path.
        let base = unique_tmp("cold-fp-mutable-rev");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        // Same size, DIFFERENT bytes: the cheap path (same marker) would bind
        // them EQUAL; only a full digest splits them.
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[1u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[2u8; 4096],
        );
        // Otherwise valid marker (files cover the shard) but a mutable revision.
        let marker = br#"{"repo":"acme/base","revision":"main","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#;
        std::fs::write(dir_a.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        std::fs::write(dir_b.join(DOWNLOAD_COMPLETE_MARKER), marker).unwrap();
        assert!(
            read_download_manifest(&dir_a).is_none(),
            "a mutable (non-40-hex) revision must be rejected outright"
        );
        assert_ne!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "a mutable-revision marker must not take the cheap path: full digest must split differing bytes"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn covers_all_shards_requires_single_component_basename() {
        let shards = vec!["model.safetensors".to_string()];
        let manifest = |files: &[&str]| DownloadManifest {
            repo: Some("acme/base".to_string()),
            revision: "deadbeef".to_string(),
            files: files.iter().map(|s| s.to_string()).collect(),
        };
        // Positive: the bare top-level basename covers (cheap path preserved).
        assert!(manifest(&["model.safetensors"]).covers_all_shards(&shards));
        // Negative: any directory prefix / absolute / dot segment names a
        // DIFFERENT (or malformed) file and must fall through to full digest.
        assert!(!manifest(&["weights/model.safetensors"]).covers_all_shards(&shards));
        assert!(!manifest(&["/model.safetensors"]).covers_all_shards(&shards));
        assert!(!manifest(&["../model.safetensors"]).covers_all_shards(&shards));
        assert!(!manifest(&["./model.safetensors"]).covers_all_shards(&shards));
        // Negative: a trailing slash/dot is a DIFFERENT raw string. `Path`
        // normalization would fold these back to `model.safetensors` and
        // wrongly report coverage; raw equality must reject them.
        assert!(!manifest(&["model.safetensors/"]).covers_all_shards(&shards));
        assert!(!manifest(&["model.safetensors/."]).covers_all_shards(&shards));
        assert!(!manifest(&["model.safetensors//"]).covers_all_shards(&shards));
    }

    #[test]
    fn manifest_timestamp_does_not_shift_fingerprint() {
        // Re-downloading the SAME snapshot rewrites `completedAt` but keeps
        // `repo`/`revision`; the fingerprint must not move (no false miss).
        let base = unique_tmp("cold-fp-marker-ts");
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        write_safetensors(
            &dir_a.join("model.safetensors"),
            SHARED_HEADER,
            &[9u8; 4096],
        );
        write_safetensors(
            &dir_b.join("model.safetensors"),
            SHARED_HEADER,
            &[9u8; 4096],
        );
        std::fs::write(
            dir_a.join(DOWNLOAD_COMPLETE_MARKER),
            br#"{"repo":"acme/base","revision":"cccccccccccccccccccccccccccccccccccccccc","files":["config.json","model.safetensors"],"completedAt":"2026-01-01T00:00:00Z"}"#,
        )
        .unwrap();
        std::fs::write(
            dir_b.join(DOWNLOAD_COMPLETE_MARKER),
            br#"{"repo":"acme/base","revision":"cccccccccccccccccccccccccccccccccccccccc","files":["config.json","model.safetensors"],"completedAt":"2026-07-20T12:34:56Z"}"#,
        )
        .unwrap();
        // Only the manifest `completedAt` differs; equalize the shard mtime so
        // the cheap-path fingerprint (name+size+mtime+provenance) is driven
        // purely by the identical repo+revision.
        let mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        set_shard_mtime(&dir_a.join("model.safetensors"), mtime);
        set_shard_mtime(&dir_b.join("model.safetensors"), mtime);
        assert_eq!(
            build(&dir_a).unwrap(),
            build(&dir_b).unwrap(),
            "only the manifest timestamp differs — the fingerprint must be stable"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    // GLOBAL is a process-wide OnceLock, so this must stay the ONLY test in
    // the binary that initializes it: one test, ordered assertions.
    #[test]
    fn stats_reflect_env_overridden_init() {
        let before = cold_cache_stats();
        assert!(
            !before.enabled,
            "GLOBAL initialized before the only init test ran"
        );
        assert_eq!(before.hits, 0.0);
        assert!(before.root.is_empty());
        assert!(cold_cache_stats_snapshot().is_none());

        let dir = std::env::temp_dir().join(format!("mlx-cold-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let foreign_tmp = dir.join("foo.tmp");
        let foreign_data = dir.join("data.txt");
        std::fs::write(&foreign_tmp, b"foreign").unwrap();
        std::fs::write(&foreign_data, b"data").unwrap();
        #[cfg(unix)]
        let parent_mode = {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(&dir).unwrap().permissions().mode() & 0o7777
        };

        // SAFETY: this is the only test in the binary touching
        // MLX_COLD_CACHE_DIR and nothing else reads it concurrently.
        unsafe { std::env::set_var(COLD_CACHE_DIR_ENV, &dir) };
        let manager = global_cold_cache().expect("temp-dir cold tier must open");
        assert_eq!(manager.root(), dir.join("mlx-paged-v1"));
        assert!(manager.root().is_dir());
        assert!(
            foreign_tmp.exists(),
            "init must not delete files in the user-supplied parent dir"
        );
        assert!(foreign_data.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&dir).unwrap().permissions().mode() & 0o7777,
                parent_mode,
                "init must not chmod the user-supplied parent dir"
            );
        }

        let after = cold_cache_stats();
        assert!(after.enabled);
        assert_eq!(after.root, manager.root().display().to_string());
        assert!(after.quota_bytes > 0.0);
        assert!(cold_cache_stats_snapshot().is_some());

        // SAFETY: see above.
        unsafe { std::env::remove_var(COLD_CACHE_DIR_ENV) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Uses the non-global helper only: never initializes GLOBAL and never
    // reads MLX_COLD_CACHE_DIR, so it stays independent of the single
    // OnceLock-initializing test above.
    #[cfg(unix)]
    #[test]
    fn managed_child_symlink_or_file_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("mlx-cold-symlink-{}", std::process::id()));
        let victim = base.join("victim");
        std::fs::create_dir_all(&victim).unwrap();
        let marker = victim.join("marker.txt");
        let victim_tmp = victim.join("foo.tmp");
        std::fs::write(&marker, b"marker").unwrap();
        std::fs::write(&victim_tmp, b"tmp").unwrap();
        let victim_mode = std::fs::metadata(&victim).unwrap().permissions().mode() & 0o7777;

        let parent = base.join("parent");
        std::fs::create_dir_all(&parent).unwrap();
        std::os::unix::fs::symlink(&victim, parent.join(MANAGED_SUBDIR)).unwrap();
        assert!(
            open_managed_cold_cache(&parent).is_none(),
            "a symlinked managed child must be refused, not followed"
        );
        assert!(marker.exists());
        assert!(victim_tmp.exists());
        assert_eq!(
            std::fs::metadata(&victim).unwrap().permissions().mode() & 0o7777,
            victim_mode,
            "refusal must precede any chmod through the link"
        );

        let file_parent = base.join("parent-file");
        std::fs::create_dir_all(&file_parent).unwrap();
        std::fs::write(file_parent.join(MANAGED_SUBDIR), b"not a directory").unwrap();
        assert!(
            open_managed_cold_cache(&file_parent).is_none(),
            "a non-directory managed child must be refused"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    /// Each recorder must move its own counter and ONLY its own. Run against a
    /// fresh instance, so every count starts at zero and the whole snapshot can
    /// be compared exactly — a recorder wired to the wrong field, or bumping
    /// two at once, changes a field this asserts on.
    #[test]
    fn each_sidecar_recorder_moves_only_its_own_counter() {
        let counters = ColdSidecarCounters::default();
        assert_eq!(counters.snapshot(), ColdSidecarTelemetry::default());

        counters.record_capture_reached();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                ..Default::default()
            }
        );

        counters.record_chain_empty();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                ..Default::default()
            }
        );

        counters.record_boundary_skip();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                ..Default::default()
            }
        );

        counters.record_already_persisted();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                already_persisted: 1,
                ..Default::default()
            }
        );

        counters.record_enqueued();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                already_persisted: 1,
                enqueued: 1,
                ..Default::default()
            }
        );

        counters.record_queue_drop();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                already_persisted: 1,
                enqueued: 1,
                queue_drops: 1,
                ..Default::default()
            }
        );

        counters.record_install();
        assert_eq!(
            counters.snapshot(),
            ColdSidecarTelemetry {
                capture_reached: 1,
                chain_empty: 1,
                boundary_skips: 1,
                already_persisted: 1,
                enqueued: 1,
                queue_drops: 1,
                installed: 1,
            }
        );
    }

    /// The process-wide instance the capture paths actually record into is the
    /// same type, so a call through the free function lands in the same field.
    #[test]
    fn the_process_wide_counters_are_the_ones_the_capture_paths_record_into() {
        let _serialized = sidecar_counter_test_lock();
        let before = cold_sidecar_telemetry();
        cold_sidecar_counters().record_boundary_skip();
        cold_sidecar_counters().record_capture_reached();
        let after = cold_sidecar_telemetry();
        assert_eq!(after.boundary_skips, before.boundary_skips + 1);
        assert_eq!(after.capture_reached, before.capture_reached + 1);
    }

    /// The napi mirror must carry each counter into the field of the SAME name.
    ///
    /// Asserted as a DELTA with a distinct increment per field, never as
    /// equality against a fixed snapshot: the counters are one process-wide
    /// static that earlier tests have already moved, so absolute values are not
    /// reproducible — and, more importantly, equal absolute values would let a
    /// cross-wired field (`capture_reached: telemetry.chain_empty`) pass
    /// whenever the two counters happened to agree. Distinct increments make
    /// every permutation observable.
    #[test]
    fn the_napi_sidecar_mirror_carries_each_counter_into_its_own_field() {
        let _serialized = sidecar_counter_test_lock();
        let before = cold_sidecar_stats();
        let counters = cold_sidecar_counters();
        for _ in 0..1 {
            counters.record_capture_reached();
        }
        for _ in 0..2 {
            counters.record_chain_empty();
        }
        for _ in 0..3 {
            counters.record_boundary_skip();
        }
        for _ in 0..4 {
            counters.record_already_persisted();
        }
        for _ in 0..5 {
            counters.record_enqueued();
        }
        for _ in 0..6 {
            counters.record_queue_drop();
        }
        for _ in 0..7 {
            counters.record_install();
        }
        let after = cold_sidecar_stats();
        assert_eq!(after.capture_reached - before.capture_reached, 1.0);
        assert_eq!(after.chain_empty - before.chain_empty, 2.0);
        assert_eq!(after.boundary_skips - before.boundary_skips, 3.0);
        assert_eq!(after.already_persisted - before.already_persisted, 4.0);
        assert_eq!(after.enqueued - before.enqueued, 5.0);
        assert_eq!(after.queue_drops - before.queue_drops, 6.0);
        assert_eq!(after.installed - before.installed, 7.0);

        // …and it must agree with the plain-Rust reader the parity harness
        // uses, so the two can never report different truths about the same
        // static.
        let telemetry = cold_sidecar_telemetry();
        let mirror = cold_sidecar_stats();
        assert_eq!(mirror.capture_reached, telemetry.capture_reached as f64);
        assert_eq!(mirror.chain_empty, telemetry.chain_empty as f64);
        assert_eq!(mirror.boundary_skips, telemetry.boundary_skips as f64);
        assert_eq!(mirror.already_persisted, telemetry.already_persisted as f64);
        assert_eq!(mirror.enqueued, telemetry.enqueued as f64);
        assert_eq!(mirror.queue_drops, telemetry.queue_drops as f64);
        assert_eq!(mirror.installed, telemetry.installed as f64);
    }

    /// A real manager, a real write failure, and the counter read back through
    /// the same `stats()` snapshot the napi mirror maps from.
    ///
    /// The point is that BOTH new block counters move only for their own
    /// event: the failed write must not register as a decline, and the two
    /// declines must not register as writes. Asserted with distinct counts (1
    /// vs 2) so a crossed pair cannot pass.
    #[cfg(unix)]
    #[test]
    #[cfg(unix)]
    fn a_failed_write_and_a_refused_restore_land_in_different_block_counters() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!(
            "mlx-cold-tier-block-counters-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&root);
        let Ok(manager) = mlx_paged_attn::ColdCacheManager::open_at(root.clone(), 1 << 30, 0, 4)
        else {
            eprintln!("skipping block-counter test: cold cache root would not open");
            return;
        };

        // Revoke write permission on the already-open root, so the enqueued
        // sidecar fails against the real filesystem rather than a hook.
        let _ = std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o500));
        let key = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::ConvState,
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"counters".as_slice()]),
            None,
            &[1, 2, 3, 4],
            &[],
            0,
            0,
        );
        let layout = mlx_paged_attn::ColdSidecarLayout {
            group: mlx_paged_attn::ColdGroup::ConvState,
            boundary_tokens: 16,
            num_layers: 1,
            tensors_per_layer: 1,
            dtype: "BFloat16".to_string(),
            dims: vec![2, 2],
            bytes_per_tensor: 8,
        };
        let accepted = manager
            .enqueue_sidecar(mlx_paged_attn::ColdSidecar {
                key,
                fingerprint: mlx_paged_attn::ColdCacheFingerprint::from_components([
                    b"counters".as_slice()
                ]),
                layout,
                tensors: vec![vec![0u8; 8]],
            })
            .unwrap_or(false);
        let durable = manager.drain(std::time::Duration::from_secs(10));

        manager.record_restore_decline();
        manager.record_restore_decline();

        let stats = manager.stats();
        // Every observation is taken before the root is made writable again,
        // and every assertion after it: a panic here must not unwind past the
        // restore and leave an undeletable directory in the temp dir.
        let _ = std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700));

        assert!(accepted, "the queue must accept the write it cannot land");
        assert!(
            !durable,
            "the drain must report the covered write as not durable"
        );
        assert_eq!(stats.write_errors, 1, "one write, refused by the disk");
        assert_eq!(stats.restore_declines, 2, "two restores, refused by policy");
        assert_eq!(stats.bytes_written, 0, "nothing landed");
        assert_eq!(stats.queue_drops, 0, "the queue was never full");
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0);

        drop(manager);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn write_gguf_file(path: &Path, arch: &str, seed: u8) {
        let data = [seed; 64];
        let bytes = crate::utils::gguf_test_fixtures::build_minimal_gguf(
            &[(
                "general.architecture",
                crate::utils::gguf::GgufMetaValue::String(arch.to_string()),
            )],
            &[(
                "a.weight",
                &[16],
                crate::utils::gguf::GgufTensorType::F32,
                &data,
            )],
        );
        std::fs::write(path, bytes).unwrap();
    }

    fn gguf_file_identity(path: &Path) -> crate::utils::gguf_source::GgufFileIdentity {
        let header = crate::utils::gguf::parse_gguf(path).unwrap();
        crate::utils::gguf_source::file_identity(path, &header, &std::fs::metadata(path).unwrap())
            .unwrap()
    }

    fn build_gguf(identity: &GgufIdentity) -> Option<ColdCacheFingerprint> {
        build_model_fingerprint(
            "qwen3_5",
            CheckpointFiles::Gguf(identity),
            Some(br#"{"model_type":"qwen3_5"}"#),
            &geometry(),
            &materialized(),
        )
    }

    fn gguf_dir(tag: &str) -> PathBuf {
        let dir = unique_tmp(tag);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn gguf_fingerprint_is_some_for_asset_dir_without_safetensors() {
        let dir = gguf_dir("gguf-fp-asset-dir");
        let asset = dir.join("asset");
        std::fs::create_dir_all(&asset).unwrap();
        std::fs::write(asset.join("config.json"), b"{}").unwrap();
        let main = dir.join("main.gguf");
        write_gguf_file(&main, "qwen35", 1);
        let identity = GgufIdentity::new(&[gguf_file_identity(&main)], None);

        assert!(
            build(&asset).is_none(),
            "an asset dir has no shard, so the Dir identity stays off"
        );
        let files = CheckpointFiles::new(&asset, Some(&identity));
        assert!(
            build_model_fingerprint("qwen3_5", files, Some(b"{}"), &geometry(), &materialized())
                .is_some(),
            "a GGUF load must get a fingerprint from its GGUF files"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_stable_across_reopen() {
        let dir = gguf_dir("gguf-fp-reopen");
        let main = dir.join("main.gguf");
        let companion = dir.join("mmproj.gguf");
        write_gguf_file(&main, "qwen35", 1);
        write_gguf_file(&companion, "clip", 2);
        let first = build_gguf(&GgufIdentity::new(
            &[gguf_file_identity(&main)],
            Some(&gguf_file_identity(&companion)),
        ))
        .expect("first load");
        let second = build_gguf(&GgufIdentity::new(
            &[gguf_file_identity(&main)],
            Some(&gguf_file_identity(&companion)),
        ))
        .expect("second load");
        assert_eq!(
            first, second,
            "two loads of unchanged GGUFs must share the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_changes_on_touch() {
        let dir = gguf_dir("gguf-fp-touch");
        let main = dir.join("main.gguf");
        write_gguf_file(&main, "qwen35", 1);
        let identity = GgufIdentity::new(&[gguf_file_identity(&main)], None);
        let before = build_gguf(&identity).expect("before");
        let mtime = std::fs::metadata(&main).unwrap().modified().unwrap();
        set_shard_mtime(&main, mtime - std::time::Duration::from_secs(10));
        let after = build_gguf(&identity).expect("after");
        assert_ne!(before, after, "a touched GGUF must change the fingerprint");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_changes_on_len() {
        let dir = gguf_dir("gguf-fp-len");
        let main = dir.join("main.gguf");
        write_gguf_file(&main, "qwen35", 1);
        let identity = GgufIdentity::new(&[gguf_file_identity(&main)], None);
        let before = build_gguf(&identity).expect("before");
        let mtime = std::fs::metadata(&main).unwrap().modified().unwrap();
        {
            use std::io::Write;
            let mut file = std::fs::File::options().append(true).open(&main).unwrap();
            file.write_all(&[0u8; 32]).unwrap();
        }
        set_shard_mtime(&main, mtime);
        let after = build_gguf(&identity).expect("after");
        assert_ne!(
            before, after,
            "a GGUF of another length must change the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_changes_on_companion_change() {
        let dir = gguf_dir("gguf-fp-companion");
        let main = dir.join("main.gguf");
        let first = dir.join("mmproj-a.gguf");
        let second = dir.join("mmproj-b.gguf");
        write_gguf_file(&main, "qwen35", 1);
        write_gguf_file(&first, "clip", 2);
        write_gguf_file(&second, "clip", 3);
        let main_identity = gguf_file_identity(&main);
        let with_first = build_gguf(&GgufIdentity::new(
            std::slice::from_ref(&main_identity),
            Some(&gguf_file_identity(&first)),
        ))
        .expect("first companion");
        let with_second = build_gguf(&GgufIdentity::new(
            std::slice::from_ref(&main_identity),
            Some(&gguf_file_identity(&second)),
        ))
        .expect("second companion");
        let without = build_gguf(&GgufIdentity::new(
            std::slice::from_ref(&main_identity),
            None,
        ))
        .expect("no companion");
        assert_ne!(
            with_first, with_second,
            "another companion must change the fingerprint"
        );
        assert_ne!(
            with_first, without,
            "dropping the companion must change the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_fingerprint_changes_on_header_byte() {
        let dir = gguf_dir("gguf-fp-header");
        let main = dir.join("main.gguf");
        write_gguf_file(&main, "qwen35", 1);
        let identity = GgufIdentity::new(&[gguf_file_identity(&main)], None);
        write_gguf_file(&main, "qwen36", 1);
        let rewritten = gguf_file_identity(&main);
        assert_ne!(
            rewritten.header_digest, identity.files[0].header_digest,
            "the rewrite must change a header byte"
        );
        let mut same_stat = identity.clone();
        same_stat.files[0].header_digest = rewritten.header_digest;
        assert_ne!(
            build_gguf(&identity).expect("old header"),
            build_gguf(&same_stat).expect("new header"),
            "a GGUF with another header must change the fingerprint"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_guard_detects_swap_between_snapshots() {
        let dir = gguf_dir("gguf-guard-swap");
        let main = dir.join("main.gguf");
        let companion = dir.join("mmproj.gguf");
        write_gguf_file(&main, "qwen35", 1);
        write_gguf_file(&companion, "clip", 2);
        let identity = GgufIdentity::new(
            &[gguf_file_identity(&main)],
            Some(&gguf_file_identity(&companion)),
        );
        let files = CheckpointFiles::Gguf(&identity);

        let mut guard = CheckpointLoadGuard::before_read(files, true);
        guard.record_read();
        assert!(
            guard.stable_after_fingerprint(),
            "unchanged GGUFs are stable"
        );

        let swap = |path: &Path, arch: &str| {
            let staged = path.with_extension("staged");
            write_gguf_file(&staged, arch, 9);
            std::fs::rename(&staged, path).unwrap();
        };
        let mut guard = CheckpointLoadGuard::before_read(files, true);
        swap(&companion, "clip");
        guard.record_read();
        assert!(
            !guard.stable_after_fingerprint(),
            "a companion swapped during the load must keep cold persistence off"
        );

        let mut guard = CheckpointLoadGuard::before_read(files, true);
        guard.record_read();
        swap(&main, "qwen35");
        assert!(
            !guard.stable_after_fingerprint(),
            "a main GGUF swapped after the read must keep cold persistence off"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cold_tier_shard_identity_tests {
    use super::*;

    fn unique_tmp(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CTR: AtomicU64 = AtomicU64::new(0);
        let n = CTR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen3-shard-id-{}-{tag}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn missing_dir_fails_safe_to_none() {
        let dir =
            std::env::temp_dir().join(format!("mlx-qwen3-shard-id-missing-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        assert!(
            snapshot_shard_identities(&dir).is_none(),
            "an unreadable directory must fail safe (None → cold tier stays off)"
        );
    }

    #[test]
    fn stable_when_unchanged() {
        let dir = unique_tmp("stable");
        fs::write(dir.join("model.safetensors"), b"weights-v1").unwrap();
        let a = snapshot_shard_identities(&dir).expect("snapshot A");
        let b = snapshot_shard_identities(&dir).expect("snapshot B");
        assert!(a.contains_key("model.safetensors"));
        assert!(a == b, "two snapshots of an unchanged shard must be equal");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_reinstall_swap() {
        let dir = unique_tmp("reinstall");
        let shard = dir.join("model.safetensors");
        fs::write(&shard, b"weights-v1").unwrap();
        let before = snapshot_shard_identities(&dir).expect("before");

        // Simulate a reinstall: remove + recreate with different content, so
        // both the inode (unix) and the byte length change even if the OS
        // reuses the inode.
        fs::remove_file(&shard).unwrap();
        fs::write(&shard, b"weights-v2-different-length").unwrap();
        let after = snapshot_shard_identities(&dir).expect("after");

        assert!(
            before != after,
            "a mid-load shard swap must be detected as changed"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_added_shard() {
        let dir = unique_tmp("added");
        fs::write(dir.join("model-00001-of-00002.safetensors"), b"a").unwrap();
        let before = snapshot_shard_identities(&dir).expect("before");
        fs::write(dir.join("model-00002-of-00002.safetensors"), b"b").unwrap();
        let after = snapshot_shard_identities(&dir).expect("after");
        assert!(
            before != after,
            "a shard appearing during load must be detected as changed"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ignores_non_shard_files() {
        let dir = unique_tmp("ignore");
        fs::write(dir.join("model.safetensors"), b"w").unwrap();
        fs::write(dir.join("config.json"), b"{}").unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        let snap = snapshot_shard_identities(&dir).expect("snap");
        assert_eq!(snap.len(), 1, "only .safetensors shards are tracked");
        assert!(snap.contains_key("model.safetensors"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bracket_stable_across_all_three_snapshots() {
        let dir = unique_tmp("bracket-stable");
        fs::write(dir.join("model.safetensors"), b"weights-v1").unwrap();
        let before = snapshot_shard_identities(&dir);
        let at_mmap = snapshot_shard_identities(&dir);
        let after_fp = snapshot_shard_identities(&dir);
        assert!(
            shard_identities_stable(&before, &at_mmap, &after_fp),
            "unchanged shards across the whole bracket must stay eligible for cold tier"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bracket_swap_straddling_mmap_disables() {
        // Window 1: a swap between the before-mmap snapshot and the mmap makes
        // `at_mmap` differ from `before`, even though `at_mmap == after_fp`.
        let dir = unique_tmp("bracket-window1");
        let shard = dir.join("model.safetensors");
        fs::write(&shard, b"weights-v1").unwrap();
        let before = snapshot_shard_identities(&dir);
        fs::remove_file(&shard).unwrap();
        fs::write(&shard, b"weights-v2-different-length").unwrap();
        let at_mmap = snapshot_shard_identities(&dir);
        let after_fp = snapshot_shard_identities(&dir);
        assert!(
            at_mmap == after_fp,
            "identity is stable after the straddling swap"
        );
        assert!(
            !shard_identities_stable(&before, &at_mmap, &after_fp),
            "a swap straddling the mmap must disable cold persistence"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bracket_swap_during_fingerprint_read_disables() {
        // Window 2: `before == at_mmap`, but a swap during the fingerprint read
        // makes the after-fingerprint snapshot differ → cold disabled.
        let dir = unique_tmp("bracket-window2");
        let shard = dir.join("model.safetensors");
        fs::write(&shard, b"weights-v1").unwrap();
        let before = snapshot_shard_identities(&dir);
        let at_mmap = snapshot_shard_identities(&dir);
        assert!(before == at_mmap, "no change before the fingerprint read");
        fs::remove_file(&shard).unwrap();
        fs::write(&shard, b"weights-v2-different-length").unwrap();
        let after_fp = snapshot_shard_identities(&dir);
        assert!(
            !shard_identities_stable(&before, &at_mmap, &after_fp),
            "a swap during the fingerprint read must disable cold persistence"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bracket_unreadable_at_any_checkpoint_disables() {
        let dir = unique_tmp("bracket-none");
        fs::write(dir.join("model.safetensors"), b"w").unwrap();
        let snap = snapshot_shard_identities(&dir);
        assert!(snap.is_some());
        assert!(
            !shard_identities_stable(&None, &snap, &snap),
            "an unreadable before-mmap snapshot must fail safe"
        );
        assert!(
            !shard_identities_stable(&snap, &None, &snap),
            "an unreadable at-mmap snapshot must fail safe"
        );
        assert!(
            !shard_identities_stable(&snap, &snap, &None),
            "an unreadable after-fingerprint snapshot must fail safe"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
