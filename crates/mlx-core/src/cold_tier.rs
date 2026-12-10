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
#[cfg(not(feature = "test-hooks"))]
const COLD_CACHE_DIR_ENV: &str = "MLX_COLD_CACHE_DIR";
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const COLD_CACHE_DIR_ENV: &str = "MLX_COLD_CACHE_DIR";

/// Child of `MLX_COLD_CACHE_DIR` the tier actually operates in. Opening a
/// root chmods it 0700 and deletes leftover writer temp files, so those
/// behaviors must only ever touch a directory the cache created itself,
/// never the user-supplied directory verbatim.
#[cfg(not(feature = "test-hooks"))]
const MANAGED_SUBDIR: &str = "mlx-paged-v1";
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MANAGED_SUBDIR: &str = "mlx-paged-v1";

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
#[cfg(not(feature = "test-hooks"))]
fn open_managed_cold_cache(parent: &Path) -> Option<Arc<ColdCacheManager>> {
    open_managed_cold_cache_inner(parent)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn open_managed_cold_cache(parent: &Path) -> Option<Arc<ColdCacheManager>> {
    open_managed_cold_cache_inner(parent)
}

fn open_managed_cold_cache_inner(parent: &Path) -> Option<Arc<ColdCacheManager>> {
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn try_install_cold_sidecar<T>(
    restored: Option<ColdSidecar>,
    expected_layout: &ColdSidecarLayout,
    install: impl FnOnce(&[Vec<u8>], u32) -> napi::Result<Option<T>>,
) -> napi::Result<Option<T>> {
    try_install_cold_sidecar_inner(restored, expected_layout, install)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn try_install_cold_sidecar<T>(
    restored: Option<ColdSidecar>,
    expected_layout: &ColdSidecarLayout,
    install: impl FnOnce(&[Vec<u8>], u32) -> napi::Result<Option<T>>,
) -> napi::Result<Option<T>> {
    try_install_cold_sidecar_inner(restored, expected_layout, install)
}

fn try_install_cold_sidecar_inner<T>(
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
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn sidecar_counter_test_lock() -> std::sync::MutexGuard<'static, ()> {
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

mod types {
    use std::collections::HashMap;
    use std::fs;
    use std::path::Path;

    use sha2::{Digest, Sha256};

    use super::{shard_identities_stable, snapshot_shard_identities};
    use crate::utils::gguf_source::GgufIdentity;

    /// Filesystem identity of one weight shard, used to detect a mid-load
    /// model-directory swap. `dev`/`ino` change when a separate process
    /// reinstalls a shard as a new file (the common reinstall pattern), and
    /// `len`/`mtime` catch an in-place rewrite. Equality across a snapshot pair
    /// means the mmap'd inode is still the file the cold-tier fingerprint will
    /// read.
    #[derive(PartialEq)]
    pub struct ShardIdentity {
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

        pub(super) fn fingerprint_component(&self) -> Vec<u8> {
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
    pub enum CheckpointFiles<'a> {
        Dir(&'a Path),
        Gguf(&'a GgufIdentity),
    }

    impl<'a> CheckpointFiles<'a> {
        pub fn new(dir: &'a Path, gguf: Option<&'a GgufIdentity>) -> Self {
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

        pub(super) fn snapshot(&self) -> Option<HashMap<String, ShardIdentity>> {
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

    pub struct CheckpointLoadGuard<'a> {
        files: CheckpointFiles<'a>,
        enabled: bool,
        before_read: Option<HashMap<String, ShardIdentity>>,
        after_read: Option<HashMap<String, ShardIdentity>>,
    }

    impl<'a> CheckpointLoadGuard<'a> {
        pub fn before_read(files: CheckpointFiles<'a>, enabled: bool) -> Self {
            Self {
                files,
                enabled,
                before_read: if enabled { files.snapshot() } else { None },
                after_read: None,
            }
        }

        pub fn record_read(&mut self) {
            self.after_read = if self.enabled {
                self.files.snapshot()
            } else {
                None
            };
        }

        pub fn stable_after_fingerprint(&self) -> bool {
            self.enabled
                && shard_identities_stable(
                    &self.before_read,
                    &self.after_read,
                    &self.files.snapshot(),
                )
        }
    }

    /// Cache geometry whose drift must invalidate persisted blocks.
    pub struct ColdTierGeometry {
        pub block_size: u64,
        pub num_layers: u64,
        pub num_kv_heads: u64,
        pub head_size: u64,
        pub cache_dtype: String,
    }

    /// The dashboard download manifest's trusted fields: the pinned commit
    /// `revision`, the source `repo`, and the `files` the snapshot contains.
    pub struct DownloadManifest {
        pub repo: Option<String>,
        pub revision: String,
        pub files: Vec<String>,
    }

    impl DownloadManifest {
        /// True when the manifest lists every on-disk shard, so its immutable
        /// repo+revision fully pins those exact bytes. Coverage is decided by raw
        /// string equality: on-disk shards are top-level basenames, so only a
        /// byte-for-byte equal manifest entry names the same repo-relative file. A
        /// directory prefix, absolute path, or trailing slash/dot is a DIFFERENT or
        /// malformed entry and never covers a bare basename.
        pub fn covers_all_shards(&self, shard_names: &[String]) -> bool {
            shard_names.iter().all(|shard| {
                // Raw equality, NOT path normalization: `Path::components()` would
                // fold `x/`, `x/.`, `x//` back to `x` and wrongly report coverage.
                self.files.iter().any(|file| file == shard)
            })
        }

        /// Immutable identity bytes: `repo\0revision`. Excludes the manifest's
        /// `completedAt` timestamp so re-downloading the SAME snapshot does not
        /// shift the fingerprint.
        pub(super) fn identity_bytes(&self) -> Vec<u8> {
            let mut identity = Vec::new();
            if let Some(repo) = &self.repo {
                identity.extend_from_slice(repo.as_bytes());
            }
            identity.push(0);
            identity.extend_from_slice(self.revision.as_bytes());
            identity
        }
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

    enum StreamingSha256Inner {
        #[cfg(windows)]
        Cng(CngSha256),
        Fallback(Sha256),
    }

    /// Streaming SHA-256 over arbitrary shard bytes.
    ///
    /// On Windows, uses hardware-accelerated Win32 CNG (`bcrypt.dll`, which leverages
    /// ARMv8 SHA-256 / x86 SHA-NI instructions where `sha2` falls back to software on
    /// Windows ARM64) and transparently falls back to `sha2::Sha256` if CNG init fails.
    pub struct StreamingSha256(StreamingSha256Inner);

    impl StreamingSha256 {
        pub fn new() -> Self {
            #[cfg(windows)]
            {
                if let Some(cng) = CngSha256::new() {
                    return Self(StreamingSha256Inner::Cng(cng));
                }
            }
            Self(StreamingSha256Inner::Fallback(Sha256::new()))
        }

        pub fn update(&mut self, data: &[u8]) {
            match &mut self.0 {
                #[cfg(windows)]
                StreamingSha256Inner::Cng(cng) => cng.update(data),
                StreamingSha256Inner::Fallback(hasher) => hasher.update(data),
            }
        }

        pub fn finalize(self) -> Option<[u8; 32]> {
            match self.0 {
                #[cfg(windows)]
                StreamingSha256Inner::Cng(cng) => cng.finalize(),
                StreamingSha256Inner::Fallback(hasher) => Some(hasher.finalize().into()),
            }
        }

        #[cfg(all(any(test, feature = "test-hooks"), windows))]
        #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
        pub fn is_cng(&self) -> bool {
            matches!(self.0, StreamingSha256Inner::Cng(_))
        }
    }

    impl Default for StreamingSha256 {
        fn default() -> Self {
            Self::new()
        }
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use types::{
    CheckpointFiles, CheckpointLoadGuard, ColdTierGeometry, DownloadManifest, ShardIdentity,
    StreamingSha256,
};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use types::{CheckpointFiles, CheckpointLoadGuard, ColdTierGeometry, ShardIdentity};
#[cfg(not(feature = "test-hooks"))]
use types::{DownloadManifest, StreamingSha256};

/// Snapshot the on-disk identity of every top-level `.safetensors` shard in
/// `dir` — the SAME shard set the cold-tier fingerprint
/// (`cold_tier::build_model_fingerprint` → `shard_file_names`) covers.
///
/// Returns `None` if the directory or any shard's metadata cannot be read;
/// the caller treats `None` as "changed" and leaves cold persistence off
/// (fail-safe). Keyed by file name so an added/removed shard between two
/// snapshots also compares unequal.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn snapshot_shard_identities(dir: &Path) -> Option<HashMap<String, ShardIdentity>> {
    snapshot_shard_identities_inner(dir)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn snapshot_shard_identities(dir: &Path) -> Option<HashMap<String, ShardIdentity>> {
    snapshot_shard_identities_inner(dir)
}

fn snapshot_shard_identities_inner(dir: &Path) -> Option<HashMap<String, ShardIdentity>> {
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn shard_identities_stable(
    before_mmap: &Option<HashMap<String, ShardIdentity>>,
    at_mmap: &Option<HashMap<String, ShardIdentity>>,
    after_fingerprint: &Option<HashMap<String, ShardIdentity>>,
) -> bool {
    shard_identities_stable_inner(before_mmap, at_mmap, after_fingerprint)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn shard_identities_stable(
    before_mmap: &Option<HashMap<String, ShardIdentity>>,
    at_mmap: &Option<HashMap<String, ShardIdentity>>,
    after_fingerprint: &Option<HashMap<String, ShardIdentity>>,
) -> bool {
    shard_identities_stable_inner(before_mmap, at_mmap, after_fingerprint)
}

fn shard_identities_stable_inner(
    before_mmap: &Option<HashMap<String, ShardIdentity>>,
    at_mmap: &Option<HashMap<String, ShardIdentity>>,
    after_fingerprint: &Option<HashMap<String, ShardIdentity>>,
) -> bool {
    match (before_mmap, at_mmap, after_fingerprint) {
        (Some(before), Some(at), Some(after)) => before == at && at == after,
        _ => false,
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve_persist_cold(
    model_type: &str,
    env_value: Option<&str>,
    config_flag: Option<bool>,
) -> bool {
    resolve_persist_cold_inner(model_type, env_value, config_flag)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_persist_cold(
    model_type: &str,
    env_value: Option<&str>,
    config_flag: Option<bool>,
) -> bool {
    resolve_persist_cold_inner(model_type, env_value, config_flag)
}

fn resolve_persist_cold_inner(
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
#[cfg(not(feature = "test-hooks"))]
const DOWNLOAD_COMPLETE_MARKER: &str = ".mlx-download-complete.json";
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DOWNLOAD_COMPLETE_MARKER: &str = ".mlx-download-complete.json";

/// Read-buffer size for the single-threaded streaming shard digest (`<= 16 MiB`).
/// Bounds peak memory regardless of shard size.
const FULL_DIGEST_CHUNK: usize = 1024 * 1024;

/// Shard size threshold above which `full_shard_digest` overlaps disk reads
/// with SHA-256 hashing via a bounded 2-slot ping-pong buffer channel.
#[cfg(not(feature = "test-hooks"))]
const DOUBLE_BUFFER_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DOUBLE_BUFFER_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024;

/// Chunk size for the double-buffered large-shard reader (`4 MiB` × 2 buffers =
/// `8 MiB` bounded peak host memory per shard).
#[cfg(not(feature = "test-hooks"))]
const DOUBLE_BUFFER_CHUNK_BYTES: usize = 4 * 1024 * 1024;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DOUBLE_BUFFER_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Upper bound on concurrent shard hashing threads in `push_dir_identity`.
const PARALLEL_SHARD_MAX_WORKERS: usize = 8;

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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn build_model_fingerprint(
    model_type: &str,
    files: CheckpointFiles<'_>,
    config_json: Option<&[u8]>,
    geometry: &ColdTierGeometry,
    weights: &WeightsResident,
) -> Option<ColdCacheFingerprint> {
    build_model_fingerprint_inner(model_type, files, config_json, geometry, weights)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn build_model_fingerprint(
    model_type: &str,
    files: CheckpointFiles<'_>,
    config_json: Option<&[u8]>,
    geometry: &ColdTierGeometry,
    weights: &WeightsResident,
) -> Option<ColdCacheFingerprint> {
    build_model_fingerprint_inner(model_type, files, config_json, geometry, weights)
}

fn build_model_fingerprint_inner(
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
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub static IDENTITY_READS: AtomicU64 = AtomicU64::new(0);

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn push_dir_identity(dir: &Path, components: &mut Vec<Vec<u8>>) -> Option<()> {
    push_dir_identity_inner(dir, components)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn push_dir_identity(dir: &Path, components: &mut Vec<Vec<u8>>) -> Option<()> {
    push_dir_identity_inner(dir, components)
}

fn push_dir_identity_inner(dir: &Path, components: &mut Vec<Vec<u8>>) -> Option<()> {
    #[cfg(any(test, feature = "test-hooks"))]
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

/// Content digest for one `.safetensors` shard on the non-manifest fallback path.
///
/// Streams SHA-256 over the ENTIRE file with the stable legacy prefix
/// `b"mlx-node:cold-shard-full:v1\0" || size.to_le_bytes() || file_bytes` for
/// every shard size, preserving bit-for-bit cache identity compatibility across
/// upgrades. Shards larger than [`DOUBLE_BUFFER_THRESHOLD_BYTES`] (`16 MiB`)
/// Alignment for `F_NOCACHE` shard digest reads on Apple Silicon (16 KiB).
#[cfg(not(feature = "test-hooks"))]
const DIGEST_IO_ALIGN: usize = 16 * 1024;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DIGEST_IO_ALIGN: usize = 16 * 1024;

mod aligned_digest_buf {
    use super::DIGEST_IO_ALIGN;

    /// 16 KiB-aligned reusable read buffer for `F_NOCACHE` shard SHA-256 digesting.
    pub struct AlignedDigestBuf {
        ptr: std::ptr::NonNull<u8>,
        len: usize,
        layout: std::alloc::Layout,
    }

    // SAFETY: `AlignedDigestBuf` owns a uniquely allocated heap region with no
    // interior mutability or thread-local affinity.
    unsafe impl Send for AlignedDigestBuf {}

    impl AlignedDigestBuf {
        pub fn new(min_bytes: usize) -> Option<Self> {
            let len = min_bytes.max(1).checked_next_multiple_of(DIGEST_IO_ALIGN)?;
            let layout = std::alloc::Layout::from_size_align(len, DIGEST_IO_ALIGN).ok()?;
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            let ptr = std::ptr::NonNull::new(raw)?;
            Some(Self { ptr, len, layout })
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[cfg(feature = "test-hooks")]
        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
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
}

#[cfg(not(feature = "test-hooks"))]
use aligned_digest_buf::AlignedDigestBuf;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use aligned_digest_buf::AlignedDigestBuf;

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
#[cfg(not(feature = "test-hooks"))]
fn full_shard_digest(path: &Path) -> Option<(u64, [u8; 32])> {
    full_shard_digest_with_params(
        path,
        DOUBLE_BUFFER_THRESHOLD_BYTES,
        DOUBLE_BUFFER_CHUNK_BYTES,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn full_shard_digest(path: &Path) -> Option<(u64, [u8; 32])> {
    full_shard_digest_with_params(
        path,
        DOUBLE_BUFFER_THRESHOLD_BYTES,
        DOUBLE_BUFFER_CHUNK_BYTES,
    )
}

#[cfg(not(feature = "test-hooks"))]
fn full_shard_digest_with_params(
    path: &Path,
    double_buffer_threshold: u64,
    double_buffer_chunk_bytes: usize,
) -> Option<(u64, [u8; 32])> {
    full_shard_digest_with_params_inner(path, double_buffer_threshold, double_buffer_chunk_bytes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn full_shard_digest_with_params(
    path: &Path,
    double_buffer_threshold: u64,
    double_buffer_chunk_bytes: usize,
) -> Option<(u64, [u8; 32])> {
    full_shard_digest_with_params_inner(path, double_buffer_threshold, double_buffer_chunk_bytes)
}

fn full_shard_digest_with_params_inner(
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
            if n < buf.len() && total_read == size {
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
                let hit_eof = n < buf.len() && total_read == size;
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

/// Parse the download marker. `None` when the marker is absent, unparseable,
/// or missing the required `revision` — it is trusted provenance only when
/// fully formed; otherwise the full-digest fallback establishes identity.
#[cfg(not(feature = "test-hooks"))]
fn read_download_manifest(dir: &Path) -> Option<DownloadManifest> {
    read_download_manifest_inner(dir)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn read_download_manifest(dir: &Path) -> Option<DownloadManifest> {
    read_download_manifest_inner(dir)
}

fn read_download_manifest_inner(dir: &Path) -> Option<DownloadManifest> {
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

/// Convert one [`ColdCacheManager`]'s counters into [`ColdCacheStatsJs`].
///
/// The source snapshot is DESTRUCTURED rather than field-accessed, so a
/// counter added to `ColdCacheStats` and forgotten here fails to compile.
pub(crate) fn cold_cache_stats_from_manager(manager: &ColdCacheManager) -> ColdCacheStatsJs {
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
        Some(manager) => cold_cache_stats_from_manager(&manager),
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
