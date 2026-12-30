//! Auto-tuned Metal allocator cache limit + per-session memory hygiene.
//!
//! Python `mlx-lm` caps the Metal allocator's free-pool via
//! `mx.set_wired_limit(...)` at server startup and calls `mx.clear_cache()`
//! every 256 decode steps. We already mirror both of those: `WiredLimitContext`
//! (see `crates/mlx-core/src/stream.rs`) sets the wired limit at model load
//! and the FLAT `DecodeStep::maintain_cache` default (`crates/mlx-core/src/
//! engine/backend.rs`) drains the pool via `clear_cache()` every 256 decode
//! steps inside each generative model. The piece that was still missing was an
//! explicit ceiling on how large the MLX allocator's free-pool may grow
//! between decode loops — on a 128GB M3 Max the default ceiling is the full
//! `max_recommended_working_set_size` (~96GB), so the pool slowly climbs to
//! that value and never drains on an idle process.
//!
//! ## Why a coordinator (not a one-shot function)
//!
//! `set_cache_limit` is a process-wide knob. An MLX-Node server can host
//! multiple generative models simultaneously (`ModelRegistry` has no upper
//! bound on concurrent `register()` calls). A naive
//! `apply_auto_cache_limit(model_bytes)` called from each model's `load()`
//! is a last-write-wins race: loading a small VLM after a big LM would
//! silently shrink the ceiling below the LM's working set.
//!
//! [`CacheLimitCoordinator`] tracks the live per-model deltas contributed
//! by each loaded model. Every call to [`CacheLimitCoordinator::register`]
//! returns a [`CacheLimitGuard`] tied to that model's lifetime. The
//! guard's `Drop` removes the entry and recomputes the ceiling, so
//! unloading one model reshapes the cap without ever leaving the
//! previously-capped value in place for a cold process — an empty
//! coordinator leaves the last automatic cap alone. A temporary model ceiling
//! instead restores the prior cap when no independent policy remains.
//!
//! ## Baseline choice: deterministic model-owned weight bytes
//!
//! Each caller passes its own delta computed as
//! `params.values().map(|a| a.nbytes()).sum::<usize>()` — the sum of
//! every weight array the model owns, in bytes. This value is:
//!
//!   - **Deterministic** — a pure function of the checkpoint and dtype
//!     layout, identical on every load.
//!   - **Model-local** — nothing the model does NOT own can contaminate
//!     the number, so there is no interaction with concurrent inference
//!     threads on a process-wide counter.
//!   - **Composable** — deltas sum naturally across models, so loading
//!     two models grows the cap to cover BOTH and unloading one shrinks
//!     it cleanly back to the survivor's footprint.
//!
//! An earlier iteration sampled `get_active_memory()` before/after the
//! load closure and used the delta. That was wrong: `get_active_memory()`
//! is a process-wide counter, so a concurrent inference thread
//! allocating between the before/after samples contaminated the delta
//! with memory that did not belong to the loading model, and the
//! corresponding unregister then shrunk the cap by the wrong amount. A
//! process-wide `LOAD_MUTEX` could serialize loads against each other
//! but could NOT serialize a load against live inference, so the race
//! was structurally unfixable without either blocking all inference
//! across load boundaries or abandoning the active-memory sample.
//! Deterministic weight bytes avoid the problem entirely — nothing in
//! the formula depends on observing process-global state, so there is
//! no race surface.
//!
//! ## Budget-based cap formula
//!
//! Earlier rounds computed the cap as `min(sum(weights) * 7/4, wired *
//! 3/5)`. That expression did NOT model the actual memory budget: the
//! `wired * 3/5` clamp scales only with the machine, not with how much
//! of wired the weights already occupy. Two real failure modes:
//!
//!   - **96 GB wired, 36 GB weights** → `96 * 0.6 = 57.6 GB` cap, peak
//!     memory ≈ `36 + 57.6 + ~10 driver` = 103 GB, which exceeds 96 GB
//!     wired and makes the whole system laggy.
//!   - **48 GB wired, 36 GB weights** → `48 * 0.6 = 28.8 GB` cap, peak
//!     ≈ `36 + 28.8 + ~10` = 75 GB → OOM, the model literally can't
//!     run.
//!
//! The new formula subtracts what is NOT the freelist from wired and
//! gives the remainder to MLX:
//!
//! ```text
//! cap = wired - weights - paged pools - overhead - headroom (if positive)
//!     = MIN_FREELIST_BYTES (1 GiB)                      (otherwise)
//! ```
//!
//! where
//!
//!   - **overhead** = `max(4 GiB, wired / 20)` — Metal driver state, MoE
//!     transpose cache, command buffer pool, kernel pipelines. Scales
//!     with system size with a floor for small-RAM hosts.
//!   - **headroom** = `max(4 GiB, wired / 10)` — reserved for macOS and
//!     other apps so the system stays responsive. Overridable via
//!     `MLX_GPU_HEADROOM_GB`.
//!
//! Private paged-KV pools are registered separately because their Metal
//! buffers are invisible to MLX's allocator counters. If weights + pools +
//! overhead + headroom already exceed wired (tight-fit
//! territory) we floor the freelist at 1 GiB so the allocator still
//! has something to reuse — MLX will churn but the model at least
//! runs.
//!
//! When wired is 0 (non-Metal machine or query failed) we fall back to
//! `max(weights * 3/2 - paged pools, 1 GiB)`, the same flavour of fixed
//! multiplier as the old formula's baseline term without double-budgeting
//! a known private pool.
//!
//! ## Env overrides (precedence)
//!
//!   1. `MLX_CACHE_LIMIT_GB=N` — overrides the automatic budget. `=0`
//!      skips automatic policy. Explicit model ceilings still apply.
//!   2. `MLX_GPU_HEADROOM_GB=N` — tunes only the headroom term of the
//!      auto formula. Does NOT affect the overhead term.
//!   3. Otherwise: the budget formula above.
//!
//! Models can additionally register a lifetime-scoped free-pool ceiling via
//! [`CacheLimitCoordinator::register_with_cache_limit`]. The smallest live
//! ceiling constrains the process policy; this is not a per-model memory pool.
//!
//! ## Cache hygiene (no per-request RAII)
//!
//! An earlier iteration dropped a `ClearCacheOnDrop` guard inside every
//! session command handler. That is wrong on a multi-model server: the
//! allocator's free-pool is process-wide, so flushing after a request on
//! model A discards reusable blocks belonging to model B's next turn.
//! Between-turn draining now lives on the TS side (`@mlx-node/server`'s
//! idle sweeper — drains only when the whole process is idle for
//! `idleClearCacheMs`). The decode-loop `clear_cache()` fired every 256
//! steps is untouched.
//!
//! ## Decode-time ceiling (turn-scoped, see [`decode_cache_limit`])
//!
//! The load-time cap above is a *safety* ceiling (tens of GB on a big
//! host). A speculative decode loop needs nothing like that: each verify
//! cycle allocates a few dozen MiB of short-lived outputs and frees them
//! before the next cycle, so the free-pool only has to be large enough to
//! hand the next cycle its buffers back. Anything beyond that is resident
//! memory the process holds for no benefit until the next 256-token
//! `clear_cache()`. [`CacheLimitCoordinator::push_decode_limit`] lowers
//! the ceiling for the lifetime of a guard; the effective cap is
//! `min(load-time cap, min(model ceilings), min(active decode caps))`, recomputed on every
//! push/pop and on every model register/unregister, so a concurrent load
//! on another thread can never be clobbered by a stale "restore previous
//! value" write. An explicit `MLX_CACHE_LIMIT_GB` pin still trumps the
//! decode cap; explicit model ceilings still constrain that pin.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use napi_derive::napi;
use tracing::{debug, info, warn};

use crate::array::memory::{
    CUDA_AUTO_CACHE_LIMIT_BYTES, SetCacheLimitError,
    configure_win_wddm_cuda_mempool_release_threshold, get_active_memory, get_cache_memory,
    get_peak_memory, set_cache_limit, synchronize_and_clear_cache,
};
use crate::stream::WiredLimitContext;

/// Name of the env var that overrides the auto-computed cache limit.
///
/// Value is parsed as a floating-point GB amount:
///   - `0`   → disable (do not call `set_cache_limit`, keep MLX defaults).
///   - `N>0` → explicit cap of `N * 1GiB` bytes.
///   - unset → use the auto formula.
pub const CACHE_LIMIT_ENV: &str = "MLX_CACHE_LIMIT_GB";

/// Name of the env var that tunes only the user-headroom term of the
/// auto formula. Parsed as a non-negative floating-point GiB amount;
/// invalid values are silently ignored and the default
/// (`max(4 GiB, wired / 10)`) is used instead. Does NOT affect the
/// driver-overhead term — use `MLX_CACHE_LIMIT_GB` for a hard override.
pub const GPU_HEADROOM_ENV: &str = "MLX_GPU_HEADROOM_GB";

#[cfg(not(feature = "test-hooks"))]
const ONE_GIB: f64 = (1u64 << 30) as f64;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const ONE_GIB: f64 = (1u64 << 30) as f64;

#[cfg(not(feature = "test-hooks"))]
const GIB: u64 = 1u64 << 30;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const GIB: u64 = 1u64 << 30;

/// Absolute floor on the freelist cap, in bytes. In tight-fit territory
/// (weights + overhead + headroom ≥ wired) we still hand the allocator
/// 1 GiB so it has something to reuse — MLX will churn but at least the
/// model runs instead of thrashing the allocator on every step.
#[cfg(not(feature = "test-hooks"))]
const MIN_FREELIST_BYTES: u64 = GIB;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MIN_FREELIST_BYTES: u64 = GIB;

/// Minimum steady-state Metal freelist cap on small-RAM hosts (`wired < 16 GiB`).
const SMALL_METAL_MIN_FREELIST_BYTES: u64 = 128 << 20;

/// Live physical-bytes reader attached to a registered paged pool entry.
///
/// Returns `Some(resident_bytes)` while the backing pool is alive, or `None`
/// once the weak reference has expired so the coordinator never extends a
/// pool's lifetime past model unload.
pub type LivePoolBytesReader = std::sync::Arc<dyn Fn() -> Option<u64> + Send + Sync>;

mod internal {
    use std::collections::HashMap;

    #[derive(Clone, Copy)]
    pub enum ApplyLogLevel {
        Info,
        Debug,
    }

    #[derive(Clone, Copy)]
    pub struct PolicyOverride {
        pub wired: u64,
        pub headroom: u64,
    }

    pub(super) struct PoolEntry {
        /// Last applied charge for this pool (including `staging_bytes`),
        /// updated only when `finish_pool_mutation` applies the new total.
        pub(super) bytes: u64,
        pub(super) staging_bytes: u64,
        pub(super) live_reader: Option<super::LivePoolBytesReader>,
        /// Optional ownership token matching the attaching pool (`0` = untagged)
        /// so teardown handoff never clobbers a replacement pool's live reader
        /// when a `PoolCacheLimitGuard` id is reused.
        pub(super) live_reader_token: u64,
    }

    impl PoolEntry {
        pub(super) fn static_entry(bytes: u64, staging_bytes: u64) -> Self {
            Self {
                bytes: bytes.saturating_add(staging_bytes),
                staging_bytes,
                live_reader: None,
                live_reader_token: 0,
            }
        }

        pub(super) fn effective_bytes(&self) -> u64 {
            if let Some(reader) = &self.live_reader {
                match reader() {
                    Some(live) => live.saturating_add(self.staging_bytes),
                    None => 0,
                }
            } else {
                self.bytes
            }
        }
    }

    pub struct CoordState {
        pub(super) next_id: u64,
        /// `guard_id -> profile`: per-model weight-byte totals and optional ceilings
        /// captured by the caller as `sum(params.values().nbytes())`
        /// over every weight array the model owns. Summed (not max'd)
        /// so the cap tracks the true total working set across loaded
        /// models: unload subtracts cleanly and load adds cleanly.
        pub profiles: HashMap<u64, ModelCacheProfile>,
        /// Private paged-KV pools allocate outside MLX's freelist counters but
        /// consume the same unified-memory working-set budget.
        pub(super) pools: HashMap<u64, PoolEntry>,
        /// Weak live-byte counters handed off by torn-down pools whose
        /// underlying Metal buffers are still retained by surviving external
        /// MLX views across teardown or `PoolCacheLimitGuard` reuse.
        pub(super) orphaned_live_bytes: Vec<std::sync::Weak<std::sync::atomic::AtomicU64>>,
        /// Turn-scoped ceilings owned by active decode loops.
        pub decode_limits: HashMap<u64, u64>,
        pub limit: AppliedCacheLimit,
        /// Pool sum observed by the most recent `recompute_locked_with_inner`,
        /// so `update_pool` detects if a live reader dipped and returned while
        /// another model's recompute observed the dip.
        pub(super) last_recomputed_pools_sum: Option<u64>,
    }

    pub struct ModelCacheProfile {
        pub weight_bytes: u64,
        pub cache_limit: Option<usize>,
    }

    impl CoordState {
        pub(super) fn sum_orphaned_live_bytes(&self) -> u64 {
            self.orphaned_live_bytes
                .iter()
                .filter_map(|w| w.upgrade())
                .map(|b| b.load(std::sync::atomic::Ordering::Acquire))
                .fold(0u64, u64::saturating_add)
        }

        pub(super) fn prune_orphaned_live_bytes(&mut self) {
            self.orphaned_live_bytes.retain(|w| {
                w.upgrade()
                    .is_some_and(|b| b.load(std::sync::atomic::Ordering::Acquire) > 0)
            });
        }

        pub(super) fn sum_pools(&self) -> u64 {
            self.sum_pools_excluding(None)
        }

        pub(super) fn sum_pools_excluding(&self, exclude_id: Option<u64>) -> u64 {
            let live_entries = self
                .pools
                .iter()
                .filter(|&(&id, _)| Some(id) != exclude_id)
                .map(|(_, entry)| entry.effective_bytes())
                .fold(0u64, u64::saturating_add);
            live_entries.saturating_add(self.sum_orphaned_live_bytes())
        }

        pub fn cache_ceiling(&self) -> Option<usize> {
            self.profiles.values().filter_map(|p| p.cache_limit).min()
        }

        pub fn scoped_cache_ceiling(&self, allow_decode_limit: bool) -> Option<usize> {
            let decode = allow_decode_limit
                .then(|| self.decode_limits.values().copied().min())
                .flatten()
                .map(|cap| usize::try_from(cap).unwrap_or(usize::MAX));
            self.cache_ceiling().into_iter().chain(decode).min()
        }
    }

    /// Separates an applied cap from an unmanaged policy. Retain the prior cap
    /// while model or decode ceilings are live so removing the last one can restore
    /// it even when there is no automatic/global policy to recompute.
    #[derive(Default)]
    pub struct AppliedCacheLimit {
        pub last_applied: Option<usize>,
        pub before_scoped_limits: Option<usize>,
        /// True after a failed `set_cache_limit` so the next successful apply
        /// promotes to `INFO` even when triggered by a `Debug`-level path.
        pub last_apply_failed: bool,
    }

    impl AppliedCacheLimit {
        pub fn update(
            &mut self,
            policy: Option<usize>,
            ceiling: Option<usize>,
            set: impl FnOnce(usize) -> Option<usize>,
        ) {
            let target = match (policy, ceiling) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => self.before_scoped_limits,
            };
            let Some(target) = target else { return };
            let previous = if self.last_applied == Some(target) {
                target
            } else {
                let Some(previous) = set(target) else {
                    self.last_apply_failed = true;
                    return;
                };
                self.last_applied = Some(target);
                self.last_apply_failed = false;
                previous
            };
            if ceiling.is_some() {
                self.before_scoped_limits.get_or_insert(previous);
            } else {
                self.before_scoped_limits = None;
            }
        }
    }

    pub struct CachePolicy {
        pub limit: Option<usize>,
        pub(super) source: String,
        // Preserve the process override: explicit pins (including disabled auto)
        // bypass automatic turn limits, but model-specific ceilings still apply.
        pub allow_decode_limit: bool,
    }
}

#[cfg(feature = "test-hooks")]
use internal::PoolEntry;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use internal::{
    AppliedCacheLimit, ApplyLogLevel, CachePolicy, CoordState, ModelCacheProfile, PolicyOverride,
};
#[cfg(not(feature = "test-hooks"))]
use internal::{
    AppliedCacheLimit, ApplyLogLevel, CachePolicy, CoordState, ModelCacheProfile, PolicyOverride,
    PoolEntry,
};

/// Process-wide coordinator that owns the current MLX cache ceiling.
///
/// Register each loaded model via [`CacheLimitCoordinator::register`]; the
/// returned [`CacheLimitGuard`] unregisters on drop. All mutations are
/// serialized through a single `Mutex` — contention is low because
/// register/unregister happen once per model load/drop, not per request.
pub struct CacheLimitCoordinator {
    state: Mutex<CoordState>,
    /// Only the process-wide singleton pushes FFI `set_cache_limit` and
    /// notifies the process-wide memory governor. Local test coordinators
    /// run identical pool accounting without mutating global allocator state.
    global: bool,
    /// Test-only fake `set_cache_limit` sink so unit tests can exercise the
    /// full coordinator -> `recompute` -> `apply_limit_with` path without
    /// touching the process-wide coordinator or Metal FFI.
    #[cfg(any(test, feature = "test-hooks"))]
    test_cap: Option<Mutex<f64>>,
    /// Test-only fixed policy budget so log-level tests never read or mutate
    /// process-wide env vars or clamp on memory-limited container runners.
    #[cfg(any(test, feature = "test-hooks"))]
    test_policy: Option<PolicyOverride>,
    /// Test-only counter incremented every time `finish_pool_mutation` notifies
    /// the memory governor (`pools_changed()`).
    #[cfg(any(test, feature = "test-hooks"))]
    test_governor_notifications: std::sync::atomic::AtomicU64,
}

impl CacheLimitCoordinator {
    #[cfg(any(test, feature = "test-hooks"))]
    fn new() -> Self {
        Self::with_global(false)
    }

    fn new_global() -> Self {
        Self::with_global(true)
    }

    fn with_global(global: bool) -> Self {
        Self {
            state: Mutex::new(CoordState {
                next_id: 1,
                profiles: HashMap::new(),
                pools: HashMap::new(),
                orphaned_live_bytes: Vec::new(),
                decode_limits: HashMap::new(),
                limit: AppliedCacheLimit::default(),
                last_recomputed_pools_sum: None,
            }),
            global,
            #[cfg(any(test, feature = "test-hooks"))]
            test_cap: None,
            #[cfg(any(test, feature = "test-hooks"))]
            test_policy: None,
            #[cfg(any(test, feature = "test-hooks"))]
            test_governor_notifications: std::sync::atomic::AtomicU64::new(0),
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn new_for_test() -> Self {
        Self::new()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn new_for_log_test() -> Self {
        let mut coord = Self::new();
        coord.test_cap = Some(Mutex::new(0.0));
        coord.test_policy = Some(PolicyOverride {
            wired: 64 * GIB,
            headroom: 0,
        });
        coord
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn state_for_test(&self) -> &Mutex<CoordState> {
        &self.state
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn governor_notification_count_for_test(&self) -> u64 {
        self.test_governor_notifications
            .load(std::sync::atomic::Ordering::Acquire)
    }

    fn recompute(&self, state: &mut CoordState, log_level: ApplyLogLevel) {
        if self.global {
            recompute_locked(state, log_level);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if !self.global
            && let Some(cap) = &self.test_cap
        {
            recompute_locked_with(state, log_level, self.test_policy, |b| {
                let mut g = cap.lock().unwrap_or_else(|e| e.into_inner());
                let prev = *g;
                *g = b;
                Ok(prev)
            });
        }
    }

    fn finish_pool_mutation(
        &self,
        mut state: std::sync::MutexGuard<'_, CoordState>,
        log_level: ApplyLogLevel,
    ) {
        state.prune_orphaned_live_bytes();
        self.recompute(&mut state, log_level);
        drop(state);
        #[cfg(any(test, feature = "test-hooks"))]
        self.test_governor_notifications
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        if self.global {
            pools_changed();
        }
    }

    /// Lower the process-wide ceiling to at most `cap_bytes` for the
    /// lifetime of the returned guard (a running decode loop). Multiple
    /// live guards compose by `min`; the load-time cap is never exceeded.
    /// A `cap_bytes` of 0 is ignored (treated as "no decode cap") because a
    /// zero ceiling would make every `free` release its buffer immediately.
    pub fn push_decode_limit(&self, cap_bytes: u64) -> DecodeCacheLimitGuard {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let id = state.next_id;
        state.next_id = state.next_id.saturating_add(1);
        if cap_bytes > 0 {
            state.decode_limits.insert(id, cap_bytes);
            self.recompute(&mut state, ApplyLogLevel::Debug);
        }
        DecodeCacheLimitGuard { id }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn pop_decode_limit(&self, id: u64) {
        self.pop_decode_limit_inner(id);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn pop_decode_limit(&self, id: u64) {
        self.pop_decode_limit_inner(id);
    }

    fn pop_decode_limit_inner(&self, id: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.decode_limits.remove(&id).is_some() {
            self.recompute(&mut state, ApplyLogLevel::Debug);
        }
    }

    /// Smallest live decode cap, if any. Test/diagnostic accessor.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn active_decode_limit(&self) -> Option<u64> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.decode_limits.values().copied().min()
    }

    /// Currently applied MLX free-buffer cache cap in bytes, if the
    /// coordinator has applied a policy or scoped ceiling.
    pub fn active_cap_bytes(&self) -> Option<usize> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.limit.last_applied
    }

    /// Register a model's weight-byte footprint and return an RAII
    /// guard that unregisters it on drop.
    ///
    /// `weight_bytes` should be the sum of `nbytes()` across every
    /// weight array the model owns (`params.values().map(|a|
    /// a.nbytes()).sum::<usize>()` as a `u64`). This is a
    /// deterministic value derived from the checkpoint and dtype
    /// layout — it does NOT depend on process-wide counters, so two
    /// loads on different threads cannot contaminate each other's
    /// delta regardless of interleaving with live inference.
    ///
    /// The global cap is recomputed synchronously before this
    /// returns, so the caller observes the post-register cap by the
    /// time the guard is in hand.
    pub fn register(&self, weight_bytes: u64) -> CacheLimitGuard {
        self.register_with_cache_limit(weight_bytes, None)
    }

    /// Register weights and an optional ceiling on the shared free-buffer pool.
    /// Live ceilings compose by minimum with the automatic/global policy.
    /// `None` adds no constraint; `Some(0)` disables free-buffer retention.
    /// Dropping the guard removes both the weight accounting and the ceiling.
    pub fn register_with_cache_limit(
        &self,
        weight_bytes: u64,
        cache_limit: Option<usize>,
    ) -> CacheLimitGuard {
        let id = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let id = state.next_id;
            state.next_id = state.next_id.saturating_add(1);
            state.profiles.insert(
                id,
                ModelCacheProfile {
                    weight_bytes,
                    cache_limit,
                },
            );
            info!(
                "[cache_limit] register model guard={} weights={:.2} GB (live_guards={})",
                id,
                weight_bytes as f64 / ONE_GIB,
                state.profiles.len(),
            );
            self.recompute(&mut state, ApplyLogLevel::Info);
            id
        };
        CacheLimitGuard { id }
    }

    /// Sum of every live private paged-KV pool registered with this
    /// coordinator. Used by load-time pool sizers so a second model does
    /// not treat another model's Metal buffers as free headroom. Includes a
    /// fixed restore-staging allowance per pool; MLX cannot see these retained
    /// shared Metal allocations either. Pool registration/update arguments
    /// remain KV bytes only, so growth cannot accidentally drop the allowance.
    pub fn registered_pool_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sum_pools()
    }

    /// Sum of every live private/host KV pool registered with this coordinator
    /// excluding `exclude_id` (when `Some`). Used by pool-swap and pool-restore
    /// headroom checks so a model does not double-count its own pool bytes
    /// alongside the incoming pool footprint.
    pub fn registered_pool_bytes_excluding(&self, exclude_id: Option<u64>) -> u64 {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sum_pools_excluding(exclude_id)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn registered_pool_entry_bytes(&self, id: u64) -> Option<u64> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.pools.get(&id).map(PoolEntry::effective_bytes)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn orphaned_live_pool_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sum_orphaned_live_bytes()
    }

    /// Register `pool_bytes` only if the live pool sum is still `expected_total`.
    /// `None` means another load reserved in between; the caller should resize.
    pub fn try_register_pool_if_total_eq(
        &self,
        expected_total: u64,
        pool_bytes: u64,
    ) -> Option<PoolCacheLimitGuard> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let current = state.sum_pools();
        if current != expected_total {
            return None;
        }
        let id = state.next_id;
        state.next_id = state.next_id.saturating_add(1);
        state.pools.insert(
            id,
            PoolEntry::static_entry(pool_bytes, mlx_paged_attn::RESTORE_STAGING_BYTES),
        );
        info!(
            "[cache_limit] register paged pool guard={} bytes={:.2} GB (live_pools={})",
            id,
            pool_bytes as f64 / ONE_GIB,
            state.pools.len(),
        );
        self.finish_pool_mutation(state, ApplyLogLevel::Info);
        Some(PoolCacheLimitGuard { id })
    }

    /// Register a private paged-KV pool so the MLX freelist ceiling is
    /// debited by memory that MLX's own allocator counters cannot see. Reserve
    /// restore staging up front, avoiding callbacks under the pool upload locks.
    pub fn register_pool(&self, pool_bytes: u64) -> PoolCacheLimitGuard {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let id = state.next_id;
        state.next_id = state.next_id.saturating_add(1);
        state.pools.insert(
            id,
            PoolEntry::static_entry(pool_bytes, mlx_paged_attn::RESTORE_STAGING_BYTES),
        );
        info!(
            "[cache_limit] register paged pool guard={} bytes={:.2} GB (live_pools={})",
            id,
            pool_bytes as f64 / ONE_GIB,
            state.pools.len(),
        );
        self.finish_pool_mutation(state, ApplyLogLevel::Info);
        PoolCacheLimitGuard { id }
    }

    /// Attach (or clear) a live physical-bytes reader for a registered paged
    /// pool so coordinator queries (`registered_pool_bytes`, sibling admission,
    /// cache-limit recomputation) immediately observe delayed physical unmaps
    /// (for example when a surviving CUDA VMM external view drops after
    /// `shrink_to`).
    ///
    /// Callers must capture only a weak pool handle (`Weak<LayerKVPool>`)
    /// returning `None` once dropped so the coordinator never keeps a pool
    /// alive past model unload.
    pub fn set_pool_live_reader(&self, id: u64, reader: Option<LivePoolBytesReader>) {
        self.set_pool_live_reader_with_token(id, 0, reader);
    }

    /// Same as [`Self::set_pool_live_reader`], tagging the attached reader with
    /// an owner `token` so [`Self::handoff_orphaned_pool_bytes`] can detach it
    /// on teardown without clobbering a replacement pool on guard reuse.
    pub(crate) fn set_pool_live_reader_with_token(
        &self,
        id: u64,
        token: u64,
        reader: Option<LivePoolBytesReader>,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = state.pools.get_mut(&id) else {
            return;
        };
        let prev = entry.bytes;
        entry.live_reader = reader;
        entry.live_reader_token = token;
        let now = entry.effective_bytes();
        if now != prev {
            entry.bytes = now;
            self.finish_pool_mutation(state, ApplyLogLevel::Info);
        }
    }

    /// Hand off a weak live-byte counter for Metal buffers still retained by
    /// surviving external MLX views when the owning pool tears down, detaching
    /// the pool's reader from `guard_id` (if still owned by `token`) so bytes
    /// remain charged across guard reuse and guard drop without double-counting.
    pub(crate) fn handoff_orphaned_pool_bytes(
        &self,
        guard_id: u64,
        token: u64,
        weak_bytes: std::sync::Weak<std::sync::atomic::AtomicU64>,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        if let Some(entry) = state.pools.get_mut(&guard_id)
            && entry.live_reader_token == token
        {
            entry.live_reader = None;
            entry.live_reader_token = 0;
            if entry.bytes != entry.staging_bytes {
                entry.bytes = entry.staging_bytes;
                changed = true;
            }
        }
        if weak_bytes
            .upgrade()
            .is_some_and(|b| b.load(std::sync::atomic::Ordering::Acquire) > 0)
        {
            state.orphaned_live_bytes.push(weak_bytes);
            changed = true;
        }
        if changed {
            self.finish_pool_mutation(state, ApplyLogLevel::Info);
        }
    }

    /// Replace a live paged pool's byte accounting in place. Dynamic
    /// (grow-on-demand) pools grow their Metal footprint after load, and the
    /// cap must debit the NEW total — the entry's lifetime is still owned by
    /// the guard from `register_pool`. No-op when the id is unknown (guard
    /// already dropped) or the byte total is unchanged.
    pub fn update_pool(&self, id: u64, new_bytes: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (applied_total, changed) = {
            let Some(entry) = state.pools.get_mut(&id) else {
                return;
            };
            let new_total = new_bytes.saturating_add(entry.staging_bytes);
            // If a previously attached live reader's backing pool was dropped
            // (e.g. SSD-KV teardown dropping `LayerKVPool` and reusing this guard
            // id), detach the dead reader so explicit updates remain authoritative.
            let (applied_total, detached_dead) = match &entry.live_reader {
                Some(reader) => match reader() {
                    Some(live) => (live.saturating_add(entry.staging_bytes), false),
                    None => {
                        entry.live_reader = None;
                        entry.live_reader_token = 0;
                        (new_total, true)
                    }
                },
                None => (new_total, false),
            };
            let changed = entry.bytes != applied_total || detached_dead;
            entry.bytes = applied_total;
            (applied_total, changed)
        };
        let stale_recompute = state
            .last_recomputed_pools_sum
            .is_some_and(|prev| prev != state.sum_pools());
        if !changed && !stale_recompute {
            return;
        }
        info!(
            "[cache_limit] update paged pool guard={} bytes={:.2} GB (live_pools={})",
            id,
            applied_total as f64 / ONE_GIB,
            state.pools.len(),
        );
        self.finish_pool_mutation(state, ApplyLogLevel::Info);
    }

    /// Register a host-resident memory pool (e.g. Inkling2's host-RAM state
    /// store) without adding paged-KV `RESTORE_STAGING_BYTES`. Its exact byte
    /// total is included in [`Self::registered_pool_bytes`] so both the MLX
    /// cache ceiling and the memory governor charge it alongside private Metal
    /// pools.
    pub fn register_host_pool(&self, bytes: u64) -> HostPoolCacheLimitGuard {
        debug_assert!(
            self.global,
            "use register_host_pool_local for non-global test coordinators"
        );
        let id = self.insert_host_pool_entry(bytes);
        HostPoolCacheLimitGuard {
            owner: HostPoolOwner::Global,
            id,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn register_host_pool_local(
        self: &std::sync::Arc<Self>,
        bytes: u64,
    ) -> HostPoolCacheLimitGuard {
        let id = self.insert_host_pool_entry(bytes);
        HostPoolCacheLimitGuard {
            owner: HostPoolOwner::Local(std::sync::Arc::clone(self)),
            id,
        }
    }

    fn insert_host_pool_entry(&self, bytes: u64) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let id = state.next_id;
        state.next_id = state.next_id.saturating_add(1);
        state.pools.insert(id, PoolEntry::static_entry(bytes, 0));
        info!(
            "[cache_limit] register host pool guard={} bytes={:.2} MiB (live_pools={})",
            id,
            bytes as f64 / (1u64 << 20) as f64,
            state.pools.len(),
        );
        self.finish_pool_mutation(state, ApplyLogLevel::Info);
        id
    }

    /// Replace a live host pool's exact byte accounting in place (without
    /// adding `RESTORE_STAGING_BYTES`). No-op when the id is unknown (guard
    /// already dropped) or the byte total is unchanged.
    pub fn update_host_pool(&self, id: u64, new_bytes: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = state.pools.get_mut(&id) else {
            return;
        };
        if entry.bytes == new_bytes && entry.live_reader.is_none() {
            return;
        }
        entry.live_reader = None;
        entry.bytes = new_bytes;
        self.finish_pool_mutation(state, ApplyLogLevel::Debug);
    }

    #[cfg(not(feature = "test-hooks"))]
    fn unregister(&self, id: u64) {
        self.unregister_inner(id);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn unregister(&self, id: u64) {
        self.unregister_inner(id);
    }

    fn unregister_inner(&self, id: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.profiles.remove(&id).is_some() {
            // Recompute the surviving policy, restoring the pre-ceiling cap
            // when the last temporary model constraint disappears.
            self.recompute(&mut state, ApplyLogLevel::Info);
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn unregister_pool(&self, id: u64) {
        self.unregister_pool_inner(id);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn unregister_pool(&self, id: u64) {
        self.unregister_pool_inner(id);
    }

    fn unregister_pool_inner(&self, id: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.pools.remove(&id).is_some() {
            self.finish_pool_mutation(state, ApplyLogLevel::Info);
        }
    }
}

/// The memory governor reads the pool total itself, so it runs after the
/// coordinator's lock is released (lock order: coordinator, then governor).
fn pools_changed() {
    crate::engine::governor::governor().pools_changed();
}

/// RAII token returned from [`CacheLimitCoordinator::register`]. Dropping
/// it unregisters the delta and triggers a recompute so the cap shrinks
/// back down when a model unloads.
///
/// Each generative model keeps one of these with the owner of its native
/// weights. That is normally the JavaScript model wrapper; models that expose
/// independently retained stream handles keep it in their model-thread state
/// instead. Dropping the final owner of the weights drops the guard and
/// unregisters the model.
pub struct CacheLimitGuard {
    id: u64,
}

#[cfg(feature = "test-hooks")]
impl CacheLimitGuard {
    #[doc(hidden)]
    pub fn id(&self) -> u64 {
        self.id
    }
}

pub struct PoolCacheLimitGuard {
    id: u64,
}

impl PoolCacheLimitGuard {
    /// Coordinator id this pool entry is registered under. Captured by the
    /// growth notifier closure (id is `Copy`, no guard sharing needed) so a
    /// grown pool can `update_pool` its own entry while the guard stays put.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn id(&self) -> u64 {
        self.id
    }
}

impl Drop for PoolCacheLimitGuard {
    fn drop(&mut self) {
        coordinator().unregister_pool(self.id);
    }
}

enum HostPoolOwner {
    Global,
    #[cfg(any(test, feature = "test-hooks"))]
    Local(std::sync::Arc<CacheLimitCoordinator>),
}

/// RAII token returned from [`CacheLimitCoordinator::register_host_pool`].
/// Tracks exact host-resident pool bytes (without `RESTORE_STAGING_BYTES`)
/// and unregisters on drop.
pub struct HostPoolCacheLimitGuard {
    owner: HostPoolOwner,
    id: u64,
}

impl HostPoolCacheLimitGuard {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn update(&self, bytes: u64) {
        self.update_inner(bytes);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn update(&self, bytes: u64) {
        self.update_inner(bytes);
    }

    fn update_inner(&self, bytes: u64) {
        match &self.owner {
            HostPoolOwner::Global => coordinator().update_host_pool(self.id, bytes),
            #[cfg(any(test, feature = "test-hooks"))]
            HostPoolOwner::Local(coord) => coord.update_host_pool(self.id, bytes),
        }
    }
}

impl Drop for HostPoolCacheLimitGuard {
    fn drop(&mut self) {
        match &self.owner {
            HostPoolOwner::Global => coordinator().unregister_pool(self.id),
            #[cfg(any(test, feature = "test-hooks"))]
            HostPoolOwner::Local(coord) => coord.unregister_pool(self.id),
        }
    }
}

impl Drop for CacheLimitGuard {
    fn drop(&mut self) {
        coordinator().unregister(self.id);
    }
}

/// RAII token from [`CacheLimitCoordinator::push_decode_limit`]. Dropping
/// it removes the turn's ceiling and recomputes the effective cap, so the
/// load-time ceiling is back in force the moment the decode loop ends.
#[must_use = "dropping the guard immediately lifts the decode-time ceiling"]
pub struct DecodeCacheLimitGuard {
    id: u64,
}

#[cfg(feature = "test-hooks")]
impl DecodeCacheLimitGuard {
    #[doc(hidden)]
    pub fn id(&self) -> u64 {
        self.id
    }
}

impl Drop for DecodeCacheLimitGuard {
    fn drop(&mut self) {
        coordinator().pop_decode_limit(self.id);
    }
}

/// Smallest decode-time free-pool ceiling (bytes) that still lets a
/// speculative decode loop reuse every buffer it frees.
///
/// `transient_bytes` is the caller's estimate of the short-lived bytes one
/// verify/propose cycle allocates and frees (logits, per-layer tapes, one
/// layer's scratch, two-pass attention partials — see
/// `qwen3_5::dflash2_decode::dflash2_cycle_transient`).
///
/// ```text
/// cap = max(2 × transient, DECODE_CACHE_LIMIT_FLOOR)
/// ```
///
///   * `2×` — `BufferCache::reuse_from_cache` only hands back a buffer
///     whose size is in `[size, min(2·size, size + 2 pages))`, and the
///     sizes jitter with the accepted-draft count, so the pool must hold
///     the previous cycle's buffers while the current cycle's slightly
///     different sizes also land in it. One cycle's worth would evict
///     buffers the very next cycle wants. For contexts long enough to have
///     attention partials this puts the cap at or above the unbounded
///     pool's own end-of-turn size (Qwen3.8-27B: 525 MiB cap vs 340 MiB
///     measured at 6 K, 2.0 GiB vs 360 MiB at 32 K), i.e. the ceiling then
///     binds nothing — by design, since a 128 MiB cap at 6 K measured
///     +1.2% mean / +0.6% paired median and a 256 MiB cap could not be
///     resolved within ±1% in the time available, while the memory it
///     would return there is only tens of MiB.
///   * floor [`DECODE_CACHE_LIMIT_FLOOR`] (128 MiB) — the cap measured for
///     Qwen3.8-27B DFlash2 at a 1 K prompt (transient estimate ≈ 46 MiB,
///     no partials): in-process ABAB, 4 pairs, ms/cycle −0.8% mean / −3.7%
///     paired median vs the unbounded pool, identical output hashes, equal
///     Metal command-buffer counts (no allocation storm), end-of-turn pool
///     1.2 GiB → ≈ 190 MiB. That 1.2 GiB is dead weight: the draft's
///     sliding-window context grows every cycle until it is full, and
///     `reuse_from_cache` never matches a grown request to the smaller
///     buffer it just freed, so those pile up until the 256-token
///     `clear_cache()`. Small geometries whose estimate falls under the
///     floor are still safe: it is tiny next to any load-time cap.
///
/// Pure function; see the unit tests for the contract.
pub fn decode_cache_limit(transient_bytes: u64) -> u64 {
    transient_bytes
        .saturating_mul(2)
        .max(DECODE_CACHE_LIMIT_FLOOR)
}

/// Floor for [`decode_cache_limit`], see its docs.
pub const DECODE_CACHE_LIMIT_FLOOR: u64 = 128 << 20;

/// Access the process-wide coordinator, initializing it on first use.
pub fn coordinator() -> &'static CacheLimitCoordinator {
    static INSTANCE: OnceLock<CacheLimitCoordinator> = OnceLock::new();
    INSTANCE.get_or_init(CacheLimitCoordinator::new_global)
}

/// Process-wide lock serializing paged-KV pool growth AND load-time pool
/// reservation across models.
///
/// Growth side: each loaded model runs `try_grow_pool` on its own
/// `"mlx-model"` thread, and the headroom probe's sibling accounting
/// (`registered_pool_bytes() − own_live`) is only sound when no other grow
/// is in flight: two concurrent probes would both read the pre-grow totals,
/// both pass, and both `grow_to`, transiently holding old+new buffers whose
/// combined peak can exceed the unified-memory budget.
///
/// Load side: a loader probes live Metal headroom
/// (`load_time_pool_sizing`), allocates its `LayerKVPool`, and only then
/// debits the total via `register_pool`. Without this lock a concurrent
/// grow (or another load) reads sibling totals that miss the in-flight
/// reservation — and the loader reads totals that miss the in-flight grow
/// — so the combined old+new+new-load transient can exceed the budget.
/// Dynamic-pool loaders (qwen3_5, qwen3_5_moe) therefore hold this lock
/// across the whole sizing-probe → `LayerKVPool::new` allocation →
/// `register_pool` span, making the sibling totals a fresh read on both
/// sides.
///
/// Lock ordering: this is the OUTERMOST lock in the growth and
/// load-reservation paths — it is acquired BEFORE the coordinator mutex
/// (`register_pool` / `update_pool` / `registered_pool_bytes`), the
/// `BlockAllocator` mutex, and the pool's internal locks, so the order is
/// always growth lock → coordinator mutex and growth lock → allocator
/// mutex → pool locks. No code path may hold the coordinator mutex, the
/// allocator mutex, or a pool lock and then take this lock, and the lock
/// is never nested inside any of them.
pub(crate) fn pool_growth_lock() -> &'static Mutex<()> {
    static POOL_GROWTH_LOCK: Mutex<()> = Mutex::new(());
    &POOL_GROWTH_LOCK
}

fn recompute_locked(state: &mut CoordState, log_level: ApplyLogLevel) {
    let (summed_weights, summed_pools, policy_limit) =
        recompute_locked_with_inner(state, log_level, None, set_cache_limit);
    if cfg!(target_os = "windows") && crate::accelerator::host_has_cuda() {
        configure_win_wddm_cuda_mempool_release_threshold(
            summed_weights,
            summed_pools,
            policy_limit.map(|b| b as u64),
        );
    }
}

#[cfg(all(test, not(feature = "test-hooks")))]
fn recompute_locked_with(
    state: &mut CoordState,
    log_level: ApplyLogLevel,
    policy_override: Option<PolicyOverride>,
    set: impl FnOnce(f64) -> Result<f64, SetCacheLimitError>,
) {
    let _ = recompute_locked_with_inner(state, log_level, policy_override, set);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn recompute_locked_with(
    state: &mut CoordState,
    log_level: ApplyLogLevel,
    policy_override: Option<PolicyOverride>,
    set: impl FnOnce(f64) -> Result<f64, SetCacheLimitError>,
) {
    let _ = recompute_locked_with_inner(state, log_level, policy_override, set);
}

fn recompute_locked_with_inner(
    state: &mut CoordState,
    log_level: ApplyLogLevel,
    policy_override: Option<PolicyOverride>,
    set: impl FnOnce(f64) -> Result<f64, SetCacheLimitError>,
) -> (u64, u64, Option<usize>) {
    let summed_weights = state
        .profiles
        .values()
        .fold(0u64, |sum, p| sum.saturating_add(p.weight_bytes));
    let summed_pools = state.sum_pools();
    state.last_recomputed_pools_sum = Some(summed_pools);
    let policy = cache_policy_with_pools_sum(state, policy_override, summed_pools);
    let ceiling = state.scoped_cache_ceiling(policy.allow_decode_limit);
    let source = match ceiling {
        Some(bytes) => format!(
            "{}; scoped ceiling={:.3} GiB",
            policy.source,
            bytes as f64 / ONE_GIB
        ),
        None => policy.source,
    };
    let effective_level = if state.limit.last_apply_failed {
        ApplyLogLevel::Info
    } else {
        log_level
    };
    state.limit.update(policy.limit, ceiling, |bytes| {
        apply_limit_with(bytes, &source, effective_level, set)
    });
    (summed_weights, summed_pools, policy.limit)
}

#[cfg(all(test, not(feature = "test-hooks")))]
#[allow(dead_code)]
fn cache_policy(state: &CoordState) -> CachePolicy {
    cache_policy_with(state, None)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn cache_policy(state: &CoordState) -> CachePolicy {
    cache_policy_with(state, None)
}

/// Select the process policy independently of model and decode ceilings.
/// None means leave the allocator unmanaged, not a zero-byte pool.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
fn cache_policy_with(state: &CoordState, policy_override: Option<PolicyOverride>) -> CachePolicy {
    cache_policy_with_pools_sum(state, policy_override, state.sum_pools())
}

fn cache_policy_with_pools_sum(
    state: &CoordState,
    policy_override: Option<PolicyOverride>,
    summed_pools: u64,
) -> CachePolicy {
    if policy_override.is_none()
        && let Ok(raw) = std::env::var(CACHE_LIMIT_ENV)
    {
        let trimmed = raw.trim();
        match trimmed.parse::<f64>() {
            Ok(gib) if gib <= 0.0 => {
                return CachePolicy {
                    limit: None,
                    source: format!("env {CACHE_LIMIT_ENV}={trimmed}; auto disabled"),
                    allow_decode_limit: false,
                };
            }
            Ok(gib) => {
                return CachePolicy {
                    limit: Some((gib * ONE_GIB).round() as usize),
                    source: format!("env {CACHE_LIMIT_ENV}={trimmed}"),
                    allow_decode_limit: false,
                };
            }
            Err(_) => {
                info!(
                    "[cache_limit] Ignoring unparseable {}={:?}, using auto formula",
                    CACHE_LIMIT_ENV, raw
                );
            }
        }
    }

    let summed_weights = state
        .profiles
        .values()
        .fold(0u64, |sum, p| sum.saturating_add(p.weight_bytes));
    if summed_weights == 0 && summed_pools == 0 {
        return CachePolicy {
            limit: None,
            source: "no live model budget; restore prior independent cap if needed".into(),
            allow_decode_limit: true,
        };
    }
    let budget = policy_override.unwrap_or_else(|| {
        let metal_wired = WiredLimitContext::get_max_working_set_size() as u64;
        let wired = if metal_wired > 0 {
            metal_wired
        } else {
            crate::accelerator::caps().total_device_bytes
        };
        let headroom = if wired == 0 {
            0
        } else {
            estimate_user_headroom(wired)
        };
        PolicyOverride { wired, headroom }
    });
    let raw_limit = compute_cache_limit_with_headroom(
        summed_weights,
        summed_pools,
        budget.wired,
        budget.headroom,
    );
    // On all CUDA hosts (both Windows WDDM and Linux CUDA), clamp the
    // automatic `mlx_set_cache_limit` ceiling to `CUDA_AUTO_CACHE_LIMIT_BYTES`
    // (4 GiB) instead of letting `BufferCache` grow to tens of GiB on
    // unified-memory or large-VRAM GPUs. This lets `CudaAllocator::free()`
    // evict stale prefill buckets incrementally around 4 GiB into the warm
    // CUDA mempool instead of letting `BufferCache` drift above 4 GiB and
    // triggering synchronous multi-GiB cliff trims. Explicit
    // `MLX_CACHE_LIMIT_GB` overrides bypass this above.
    let limit = apply_cuda_auto_cache_cap(raw_limit, crate::accelerator::host_has_cuda());
    let cuda_note = if limit < raw_limit {
        format!(
            ", cuda_cap={:.1}GB",
            CUDA_AUTO_CACHE_LIMIT_BYTES as f64 / ONE_GIB
        )
    } else {
        String::new()
    };
    let source = if budget.wired == 0 {
        format!(
            "auto (weights={:.1}GB, pools={:.1}GB, wired=0 → fallback cap={:.1}GB{}, live_guards={})",
            summed_weights as f64 / ONE_GIB,
            summed_pools as f64 / ONE_GIB,
            limit as f64 / ONE_GIB,
            cuda_note,
            state.profiles.len(),
        )
    } else {
        format!(
            "auto (weights={:.1}GB, pools={:.1}GB, overhead={:.1}GB, headroom={:.1}GB, wired={:.1}GB → cap={:.1}GB{}, live_guards={})",
            summed_weights as f64 / ONE_GIB,
            summed_pools as f64 / ONE_GIB,
            estimate_metal_overhead(budget.wired) as f64 / ONE_GIB,
            budget.headroom as f64 / ONE_GIB,
            budget.wired as f64 / ONE_GIB,
            limit as f64 / ONE_GIB,
            cuda_note,
            state.profiles.len(),
        )
    };
    CachePolicy {
        limit: Some(limit as usize),
        source,
        allow_decode_limit: true,
    }
}

/// Estimate the Metal driver's own overhead footprint for the given
/// wired limit. Covers driver state, MoE weight-transpose caches,
/// command-buffer pool, kernel-pipeline state.
///
/// Scales at 5% of wired with a 4 GiB floor for small-RAM hosts where
/// even a small driver footprint matters.
#[cfg(not(feature = "test-hooks"))]
fn estimate_metal_overhead(wired: u64) -> u64 {
    core::cmp::max(4 * GIB, wired / 20)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn estimate_metal_overhead(wired: u64) -> u64 {
    core::cmp::max(4 * GIB, wired / 20)
}

/// Estimate the memory that should stay reserved for macOS and other
/// user apps so the system remains responsive during inference.
///
/// Defaults to 10% of wired with a 4 GiB floor. If `MLX_GPU_HEADROOM_GB`
/// is set and parses as a non-negative finite float, its value wins
/// (in GiB). Non-parseable or negative values are ignored.
#[cfg(not(feature = "test-hooks"))]
fn estimate_user_headroom(wired: u64) -> u64 {
    estimate_user_headroom_inner(wired)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn estimate_user_headroom(wired: u64) -> u64 {
    estimate_user_headroom_inner(wired)
}

fn estimate_user_headroom_inner(wired: u64) -> u64 {
    if let Ok(raw) = std::env::var(GPU_HEADROOM_ENV)
        && let Ok(gib) = raw.trim().parse::<f64>()
        && gib >= 0.0
        && gib.is_finite()
    {
        return (gib * GIB as f64).round() as u64;
    }
    core::cmp::max(4 * GIB, wired / 10)
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn compute_cache_limit(weights: u64, pool_bytes: u64, wired: u64) -> u64 {
    let headroom = if wired == 0 {
        0
    } else {
        estimate_user_headroom(wired)
    };
    compute_cache_limit_with_headroom(weights, pool_bytes, wired, headroom)
}

/// Apply the automatic CUDA `BufferCache` ceiling ([`CUDA_AUTO_CACHE_LIMIT_BYTES`],
/// 4 GiB) on all CUDA hosts (Windows WDDM and Linux CUDA) while leaving
/// non-CUDA hosts untouched. Tight-fit budgets below 4 GiB are never raised.
#[inline]
pub fn apply_cuda_auto_cache_cap(raw_limit: u64, is_cuda: bool) -> u64 {
    if is_cuda {
        raw_limit.min(CUDA_AUTO_CACHE_LIMIT_BYTES)
    } else {
        raw_limit
    }
}

/// Steady-state working-set ceiling for the automatic Metal free-buffer
/// cache policy when `MLX_CACHE_LIMIT_GB` is not explicitly set.
///
/// - `wired == 0` → [`MIN_FREELIST_BYTES`] (1 GiB).
/// - `wired > 0` → `(wired / 16).clamp(128 MiB, 8 GiB)`.
///
/// For `wired >= 16 GiB` (24–512 GB Macs) this evaluates to the `[1 GiB, 8 GiB]`
/// band, preventing large unified-memory Macs from retaining tens of GiB of stale
/// recycled buffers while preserving enough warm capacity for large-batch prefill
/// and speculative decode reuse without continuous `MTLBuffer`/`ResidencySet`
/// churn (e.g. 4.1–4.3 GiB freelist working set on 30B models at 2048-token
/// prefill). Below `16 GiB` (7–16 GB small-RAM Metal hosts) it scales down
/// smoothly to 128 MiB. Tight-fit budgets below `steady_cap` are never raised.
pub fn metal_steady_cache_cap(wired: u64) -> u64 {
    if wired == 0 {
        return MIN_FREELIST_BYTES;
    }
    (wired / 16).clamp(SMALL_METAL_MIN_FREELIST_BYTES, 8 * GIB)
}

/// Compute the freelist cap from total weight bytes, private pool bytes,
/// wired limit, and user headroom, using the budget formula described at the
/// top of this module.
///
/// Contract:
///   - `wired == 0` → assume non-Metal or failed query, fall back to
///     `max(weights * 3/2 - pool_bytes, 1 GiB)`.
///   - `weights + pool_bytes + overhead + headroom >= wired` → `budget_cap`
///     hits [`MIN_FREELIST_BYTES`] (1 GiB tight-fit floor).
///   - otherwise → `budget_cap = max(wired - reserved, MIN_FREELIST_BYTES)`.
///   - On Metal hosts (`crate::accelerator::host_has_metal()`), cap
///     `budget_cap` downward by [`metal_steady_cache_cap`] (`wired == 0` →
///     `1 GiB`, `wired > 0` → `(wired / 16).clamp(128 MiB, 8 GiB)`). For
///     `wired >= 16 GiB` this stays in `[1 GiB, 8 GiB]`; on small-RAM Metal
///     hosts (`wired < 16 GiB`) it caps tight-fit budgets smoothly below
///     `1 GiB` down to `128 MiB`. It never raises a tight-fit `budget_cap`,
///     leaves CPU-only and CUDA hosts untouched, and is bypassed by explicit
///     `MLX_CACHE_LIMIT_GB`.
fn compute_cache_limit_with_headroom(
    weights: u64,
    pool_bytes: u64,
    wired: u64,
    headroom: u64,
) -> u64 {
    compute_cache_limit_with_headroom_for_backend(
        weights,
        pool_bytes,
        wired,
        headroom,
        crate::accelerator::host_has_metal(),
    )
}

#[cfg(not(feature = "test-hooks"))]
fn compute_cache_limit_with_headroom_for_backend(
    weights: u64,
    pool_bytes: u64,
    wired: u64,
    headroom: u64,
    is_metal: bool,
) -> u64 {
    compute_cache_limit_with_headroom_for_backend_inner(
        weights, pool_bytes, wired, headroom, is_metal,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn compute_cache_limit_with_headroom_for_backend(
    weights: u64,
    pool_bytes: u64,
    wired: u64,
    headroom: u64,
    is_metal: bool,
) -> u64 {
    compute_cache_limit_with_headroom_for_backend_inner(
        weights, pool_bytes, wired, headroom, is_metal,
    )
}

fn compute_cache_limit_with_headroom_for_backend_inner(
    weights: u64,
    pool_bytes: u64,
    wired: u64,
    headroom: u64,
    is_metal: bool,
) -> u64 {
    if wired == 0 {
        return weights
            .saturating_mul(3)
            .saturating_div(2)
            .saturating_sub(pool_bytes)
            .max(MIN_FREELIST_BYTES);
    }
    let overhead = estimate_metal_overhead(wired);
    let reserved = weights
        .saturating_add(pool_bytes)
        .saturating_add(overhead)
        .saturating_add(headroom);
    let budget_cap = if wired <= reserved {
        MIN_FREELIST_BYTES
    } else {
        (wired - reserved).max(MIN_FREELIST_BYTES)
    };
    if is_metal {
        budget_cap.min(metal_steady_cache_cap(wired))
    } else {
        budget_cap
    }
}

/// Push a freshly computed cap through `set` (production: [`set_cache_limit`]).
/// Returns the prior cap when the FFI succeeded so the caller can update
/// `last_applied`; `None` indicates the FFI caught a C++ exception (degraded
/// Metal) and the cap was NOT applied — the caller MUST leave `last_applied`
/// untouched so the next register/unregister cycle retries.
///
/// Logging:
///   - success (`ApplyLogLevel::Info`) → `info!` for structural lifecycle
///     events (model/pool register, grow, unregister) with the new cap,
///     source, and previous cap.
///   - success (`ApplyLogLevel::Debug`) → `debug!` for high-frequency
///     per-turn / per-state updates (`push_decode_limit`, `pop_decode_limit`,
///     `update_host_pool`) with the exact same message format.
///   - failure → always `warn!` regardless of `log_level` so an operator
///     can grep logs for the explicit failure reason instead of having to
///     reason about a silent retry loop.
#[must_use]
#[cfg(not(feature = "test-hooks"))]
fn apply_limit_with(
    bytes: usize,
    source: &str,
    log_level: ApplyLogLevel,
    set: impl FnOnce(f64) -> Result<f64, SetCacheLimitError>,
) -> Option<usize> {
    apply_limit_with_inner(bytes, source, log_level, set)
}

#[must_use]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apply_limit_with(
    bytes: usize,
    source: &str,
    log_level: ApplyLogLevel,
    set: impl FnOnce(f64) -> Result<f64, SetCacheLimitError>,
) -> Option<usize> {
    apply_limit_with_inner(bytes, source, log_level, set)
}

fn apply_limit_with_inner(
    bytes: usize,
    source: &str,
    log_level: ApplyLogLevel,
    set: impl FnOnce(f64) -> Result<f64, SetCacheLimitError>,
) -> Option<usize> {
    match set(bytes as f64) {
        Ok(prev) => {
            match log_level {
                ApplyLogLevel::Info => info!(
                    "[cache_limit] cache pool cap set to {:.2} GB ({}); previous = {:.2} GB",
                    bytes as f64 / ONE_GIB,
                    source,
                    prev / ONE_GIB,
                ),
                ApplyLogLevel::Debug => debug!(
                    "[cache_limit] cache pool cap set to {:.2} GB ({}); previous = {:.2} GB",
                    bytes as f64 / ONE_GIB,
                    source,
                    prev / ONE_GIB,
                ),
            }
            Some(prev as usize)
        }
        Err(err) => {
            warn!(
                "[cache_limit] set_cache_limit({:.2} GB, {}) FAILED ({}); cap NOT applied, will \
                 retry on next register/unregister",
                bytes as f64 / ONE_GIB,
                source,
                err,
            );
            None
        }
    }
}

// ── Minimal JS-facing surface ──────────────────────────────────────
//
// We deliberately expose only two escape hatches to TypeScript:
//
//   - `clearCache()` — manual drain when callers know better than the
//     auto cadence (e.g. after a big prefill that consumed a lot of
//     scratch, or before a long idle period in a custom server). The
//     TS idle sweeper in `@mlx-node/server` calls this. Gated behind
//     an `__internal__` NAPI namespace so it does NOT land on the
//     root `require('@mlx-node/core')` object — user code has to
//     reach through `core.__internal__.clearCache` explicitly, which
//     makes the unsafe-stream caveat visible at the call site.
//   - `memoryStats()` — read-only snapshot for dashboards / debugging.
//     Stays on the root surface because it can't damage allocator
//     state.
//
// Everything else on `memory.rs` (synchronize, set_cache_limit,
// set_wired_limit, reset_peak_memory, heavy_cleanup) stays Rust-internal:
// the memory budget is owned by the native layer and manual overrides
// from JS are a footgun.

/// Snapshot of the MLX Metal allocator's memory state. All values are in
/// bytes and returned as `f64` to avoid forcing BigInt round-trips in JS.
#[napi(object, js_name = "MemoryStats")]
#[derive(Clone, Debug)]
pub struct MemoryStats {
    /// Actively-used memory (excludes the cached free-pool).
    pub active: f64,
    /// Peak memory usage since load / the last `resetPeakMemory`.
    pub peak: f64,
    /// Cache / free-pool memory currently held by the allocator.
    pub cache: f64,
    /// Metal `max_recommended_working_set_size` snapshot (0 on non-Metal).
    pub wired_limit: f64,
    /// Resident paged KV cache pool bytes allocated outside MLX's allocator.
    pub kv_pool: f64,
}

/// Drain the MLX allocator's free-pool.
///
/// @internal
///
/// This is a process-wide drain routed through MLX's default-stream
/// `mlx_synchronize()`, which does NOT wait on the custom generation
/// streams that the per-model threads run on. Calling this from user
/// code while a decode is in flight can race live Metal command buffers
/// and risk use-after-free. The only safe caller today is
/// `@mlx-node/server`'s idle sweeper, which only triggers after the
/// in-flight request counter has returned to zero.
///
/// Exposed under the `__internal__` NAPI namespace — reachable as
/// `require('@mlx-node/core').__internal__.clearCache()` and NOT on
/// the root `require('@mlx-node/core')` object. The namespace prefix
/// is a deliberate speed-bump that forces any caller to acknowledge
/// this is a private drain with custom-stream caveats; the root
/// surface stays clean of the footgun.
#[napi(namespace = "__internal__")]
pub fn clear_cache() {
    synchronize_and_clear_cache();
}

/// How long residency stays wired after the last command (Splash
/// `--idle-release`): positive seconds, `Infinity` for the process's life.
#[napi]
pub fn set_residency_keep_alive(seconds: f64) -> napi::Result<()> {
    mlx_paged_attn::residency::set_keep_alive(seconds).map_err(napi::Error::from_reason)
}

/// Return a snapshot of the MLX allocator's memory counters. Primarily
/// useful for dashboards and for debugging the `MLX_CACHE_LIMIT_GB`
/// override. Read-only — does not mutate allocator state.
#[napi]
pub fn memory_stats() -> MemoryStats {
    MemoryStats {
        active: get_active_memory(),
        peak: get_peak_memory(),
        cache: get_cache_memory(),
        wired_limit: WiredLimitContext::get_max_working_set_size() as f64,
        kv_pool: mlx_paged_attn::live_kv_pool_bytes() as f64,
    }
}
