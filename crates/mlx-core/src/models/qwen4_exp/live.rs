//! Residency facts shared with `residencyInfo()` while direct banks fill or
//! partial slots change on the model thread.
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Why the experts take partial slots instead of full direct banks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fallback {
    /// The host refused the whole bank set the store plan chose.
    LoadGate { bank_bytes: u64, budget: u64 },
    /// The store plan streams the experts through a capped store.
    StorePlan { bank_bytes: u64, cap: u64 },
}

impl std::fmt::Display for Fallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        match self {
            Self::LoadGate { bank_bytes, budget } => write!(
                f,
                "load gate: direct expert banks need {:.1} GiB, the host leaves {:.1} GiB",
                gib(*bank_bytes),
                gib(*budget)
            ),
            Self::StorePlan { bank_bytes, cap } => write!(
                f,
                "store plan: experts stream through a {:.1} GiB store, all banks need {:.1} GiB",
                gib(*cap),
                gib(*bank_bytes)
            ),
        }
    }
}

/// Where the routed experts live, as `residencyInfo().residency` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    Direct,
    HostGate,
    StorePlan,
    Rows,
}

impl Residency {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::HostGate => "host-gate",
            Self::StorePlan => "store-plan",
            Self::Rows => "rows",
        }
    }
}

/// What `residencyInfo()` reads from the JS thread while the model thread
/// updates direct-fill progress and live memory accounting.
pub struct Live {
    pub direct: AtomicBool,
    pub direct_bytes: AtomicU64,
    pub direct_layers: AtomicU64,
    pub direct_filled_layers: AtomicU64,
    pub direct_fill_in_progress: AtomicBool,
    pub weight_budget: AtomicU64,
    pub partial_expert_slots: AtomicU64,
    pub bank_budget: AtomicU64,
    pub live_non_reclaimable: AtomicU64,
    pub prefill_chunk_tokens: AtomicU64,
    /// Routed experts the slots or banks served without a read since load,
    /// and the ones a slot fill had to read.
    pub slot_hits: AtomicU64,
    pub slot_misses: AtomicU64,
    /// Bytes read from the checkpoint files since load: expert fills and
    /// row imports.
    pub bytes_read: AtomicU64,
    /// Replay passes after a tentative device route missed the slots: each
    /// pass a decode token runs again from its missed layer (on device or
    /// host routes; one token can run several) and each prefill window.
    pub route_replays: AtomicU64,
    /// Decode tokens that ran a tentative device-route pass, and those of
    /// them whose routes missed the slots.
    pub route_tries: AtomicU64,
    pub route_miss_tokens: AtomicU64,
    /// Decode layers replays ran again on device routes after reading the
    /// missed experts, and those they ran again on host routes.
    pub replayed_layers: AtomicU64,
    pub host_tail_layers: AtomicU64,
    /// Times the route guard sent decode tokens to host routes.
    pub route_guard_trips: AtomicU64,
    /// Slot fills since load, the wall time inside them, and the bytes they
    /// asked of the checkpoint files: each wanted range rounded out to
    /// 16 KiB pages, a page two ranges share read once, no bytes between
    /// two ranges.
    pub fill_calls: AtomicU64,
    pub fill_micros: AtomicU64,
    pub fill_read_bytes: AtomicU64,
    /// The share of the fill counters, `slot_misses`, `bytes_read` and
    /// `route_replays` that the decoder's prefill passes moved; decode
    /// fills and MTP verification passes are not in them.
    pub prefill_fill_calls: AtomicU64,
    pub prefill_fill_micros: AtomicU64,
    pub prefill_fill_read_bytes: AtomicU64,
    pub prefill_slot_misses: AtomicU64,
    pub prefill_bytes_read: AtomicU64,
    pub prefill_route_replays: AtomicU64,
    /// Layer-major prefill groups of two or more windows, and their windows.
    pub group_passes: AtomicU64,
    pub group_windows: AtomicU64,
    /// The `HostMemory` split behind `live_non_reclaimable`.
    pub host_wired: AtomicU64,
    pub host_compressor: AtomicU64,
    pub host_anonymous: AtomicU64,
    pub host_purgeable: AtomicU64,
    /// Plan bytes beside the experts when the residency was chosen.
    pub anonymous_need: AtomicU64,
    /// This process's MLX active plus cache bytes when the residency was
    /// chosen.
    pub self_mlx_bytes: AtomicU64,
    /// Times a store the host gate refused at load moved up to whole banks.
    pub promotions: AtomicU64,
    /// Times the gate admitted such a move but the host could not take its
    /// growth, so it stopped before any bank dropped.
    pub promotion_refusals: AtomicU64,
    /// Drafted cycles whose rows the rule set to one: the draft proposed,
    /// the verify took the anchor alone, and the engine saw no proposal.
    pub draft_one_row_cycles: AtomicU64,
    /// Decode steps that ran the rows of 2..=8 scheduled turns in one pass.
    pub lane_steps: AtomicU64,
    /// Scheduled DFlash2 verify-tree cycles since load, and the tree widths,
    /// proposal/verify/commit wall times they spent. Solo cycles are counted
    /// per turn; multi-lane cycles are counted per wave with their lane and
    /// total tree-node sums so the per-lane averages stay recoverable.
    pub tree_solo_cycles: AtomicU64,
    pub tree_solo_nodes: AtomicU64,
    pub tree_solo_propose_micros: AtomicU64,
    pub tree_solo_verify_micros: AtomicU64,
    /// The solo verify forward call (graph build plus final eval) and the
    /// final eval alone. `tree_solo_verify_micros` minus the forward time is
    /// the outer readback/sync; forward minus eval is graph build and other
    /// pre-eval host work.
    pub tree_solo_verify_forward_micros: AtomicU64,
    pub tree_solo_verify_eval_micros: AtomicU64,
    pub tree_solo_commit_micros: AtomicU64,
    pub tree_multi_cycles: AtomicU64,
    pub tree_multi_lanes: AtomicU64,
    pub tree_multi_nodes: AtomicU64,
    pub tree_multi_propose_micros: AtomicU64,
    pub tree_multi_verify_micros: AtomicU64,
    pub tree_multi_commit_micros: AtomicU64,
    pub tree_multi_accepted: AtomicU64,
    /// Time the multi-lane tree entry spent draining a previous deferred
    /// tree commit before it could propose, and how many entries paid it.
    pub tree_commit_wait_micros: AtomicU64,
    pub tree_commit_wait_calls: AtomicU64,
    /// Synchronous per-PLE-layer `ple_embeddings_tree_lanes` calls inside the
    /// multi-lane tree pass. The other PLE paths arm an async batch.
    pub tree_ple_micros: AtomicU64,
    pub tree_ple_calls: AtomicU64,
    /// The same multi-lane verify counters split by wave lane count (2, 3, 4,
    /// and 5+ wide). These sum into the aggregate fields above, including
    /// `tree_multi_accepted`.
    pub tree_multi2_cycles: AtomicU64,
    pub tree_multi2_nodes: AtomicU64,
    pub tree_multi2_verify_micros: AtomicU64,
    pub tree_multi2_accepted: AtomicU64,
    pub tree_multi3_cycles: AtomicU64,
    pub tree_multi3_nodes: AtomicU64,
    pub tree_multi3_verify_micros: AtomicU64,
    pub tree_multi3_accepted: AtomicU64,
    pub tree_multi4_cycles: AtomicU64,
    pub tree_multi4_nodes: AtomicU64,
    pub tree_multi4_verify_micros: AtomicU64,
    pub tree_multi4_accepted: AtomicU64,
    pub tree_multi_wide_cycles: AtomicU64,
    pub tree_multi_wide_nodes: AtomicU64,
    pub tree_multi_wide_verify_micros: AtomicU64,
    pub tree_multi_wide_accepted: AtomicU64,
    /// Wall time of the verify forward call (graph build plus final eval) and
    /// of the inner final eval itself. `tree_multi_verify_micros` minus the
    /// forward time is the outer readback/sync; forward minus eval is graph
    /// build and other host work before the final eval.
    pub tree_multi_verify_forward_micros: AtomicU64,
    pub tree_multi_verify_eval_micros: AtomicU64,
    /// Cached-only paged-KV prefix blocks eviction count mirrored from the
    /// adapter's block allocator. A cumulative counter, so per-turn trace rows
    /// diff it; a rising delta is the prefix cache losing hot KV.
    pub prefix_cache_evicted_blocks: AtomicU64,
    /// Monotonic `(offset, last_raw)` tracker for `prefix_cache_evicted_blocks`
    /// so SSD-KV pool rebuilds (whose fresh allocator restarts at 0) never
    /// decrease the cumulative counter.
    prefix_cache_eviction_state: Mutex<(u64, u64)>,
    pub fallback: Mutex<Option<Fallback>>,
    /// Tests hold the direct fill before its first layer until a pass waits
    /// for one.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fill_hold: FillHold,
}

/// A test's hold on the direct fill worker.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Default)]
pub struct FillHold {
    held: Mutex<bool>,
    wake: std::sync::Condvar,
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::unwrap_used)]
impl FillHold {
    pub fn hold(&self) {
        *self.held.lock().unwrap() = true;
    }

    pub fn release(&self) {
        *self.held.lock().unwrap() = false;
        self.wake.notify_all();
    }

    pub fn wait(&self) {
        let mut held = self.held.lock().unwrap();
        while *held {
            held = self.wake.wait(held).unwrap();
        }
    }
}

impl Default for Live {
    fn default() -> Self {
        Self {
            direct: AtomicBool::new(false),
            direct_bytes: AtomicU64::new(0),
            direct_layers: AtomicU64::new(0),
            direct_filled_layers: AtomicU64::new(0),
            direct_fill_in_progress: AtomicBool::new(false),
            weight_budget: AtomicU64::new(0),
            partial_expert_slots: AtomicU64::new(0),
            bank_budget: AtomicU64::new(0),
            live_non_reclaimable: AtomicU64::new(0),
            prefill_chunk_tokens: AtomicU64::new(0),
            slot_hits: AtomicU64::new(0),
            slot_misses: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            route_replays: AtomicU64::new(0),
            route_tries: AtomicU64::new(0),
            route_miss_tokens: AtomicU64::new(0),
            replayed_layers: AtomicU64::new(0),
            host_tail_layers: AtomicU64::new(0),
            route_guard_trips: AtomicU64::new(0),
            fill_calls: AtomicU64::new(0),
            fill_micros: AtomicU64::new(0),
            fill_read_bytes: AtomicU64::new(0),
            prefill_fill_calls: AtomicU64::new(0),
            prefill_fill_micros: AtomicU64::new(0),
            prefill_fill_read_bytes: AtomicU64::new(0),
            prefill_slot_misses: AtomicU64::new(0),
            prefill_bytes_read: AtomicU64::new(0),
            prefill_route_replays: AtomicU64::new(0),
            group_passes: AtomicU64::new(0),
            group_windows: AtomicU64::new(0),
            host_wired: AtomicU64::new(0),
            host_compressor: AtomicU64::new(0),
            host_anonymous: AtomicU64::new(0),
            host_purgeable: AtomicU64::new(0),
            anonymous_need: AtomicU64::new(0),
            self_mlx_bytes: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            promotion_refusals: AtomicU64::new(0),
            draft_one_row_cycles: AtomicU64::new(0),
            lane_steps: AtomicU64::new(0),
            tree_solo_cycles: AtomicU64::new(0),
            tree_solo_nodes: AtomicU64::new(0),
            tree_solo_propose_micros: AtomicU64::new(0),
            tree_solo_verify_micros: AtomicU64::new(0),
            tree_solo_verify_forward_micros: AtomicU64::new(0),
            tree_solo_verify_eval_micros: AtomicU64::new(0),
            tree_solo_commit_micros: AtomicU64::new(0),
            tree_multi_cycles: AtomicU64::new(0),
            tree_multi_lanes: AtomicU64::new(0),
            tree_multi_nodes: AtomicU64::new(0),
            tree_multi_propose_micros: AtomicU64::new(0),
            tree_multi_verify_micros: AtomicU64::new(0),
            tree_multi_commit_micros: AtomicU64::new(0),
            tree_multi_accepted: AtomicU64::new(0),
            tree_commit_wait_micros: AtomicU64::new(0),
            tree_commit_wait_calls: AtomicU64::new(0),
            tree_ple_micros: AtomicU64::new(0),
            tree_ple_calls: AtomicU64::new(0),
            tree_multi2_cycles: AtomicU64::new(0),
            tree_multi2_nodes: AtomicU64::new(0),
            tree_multi2_verify_micros: AtomicU64::new(0),
            tree_multi2_accepted: AtomicU64::new(0),
            tree_multi3_cycles: AtomicU64::new(0),
            tree_multi3_nodes: AtomicU64::new(0),
            tree_multi3_verify_micros: AtomicU64::new(0),
            tree_multi3_accepted: AtomicU64::new(0),
            tree_multi4_cycles: AtomicU64::new(0),
            tree_multi4_nodes: AtomicU64::new(0),
            tree_multi4_verify_micros: AtomicU64::new(0),
            tree_multi4_accepted: AtomicU64::new(0),
            tree_multi_wide_cycles: AtomicU64::new(0),
            tree_multi_wide_nodes: AtomicU64::new(0),
            tree_multi_wide_verify_micros: AtomicU64::new(0),
            tree_multi_wide_accepted: AtomicU64::new(0),
            tree_multi_verify_forward_micros: AtomicU64::new(0),
            tree_multi_verify_eval_micros: AtomicU64::new(0),
            prefix_cache_evicted_blocks: AtomicU64::new(0),
            prefix_cache_eviction_state: Mutex::new((0, 0)),
            fallback: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            fill_hold: FillHold::default(),
        }
    }
}

impl Live {
    #[inline]
    fn millis_to_micros(ms: f64) -> u64 {
        if ms.is_finite() && ms > 0.0 {
            (ms * 1000.0).round() as u64
        } else {
            0
        }
    }

    pub fn record_solo_tree(
        &self,
        nodes: usize,
        propose_ms: f64,
        verify_ms: f64,
        verify_forward_ms: f64,
        verify_eval_ms: f64,
    ) {
        self.tree_solo_cycles.fetch_add(1, Ordering::Relaxed);
        self.tree_solo_nodes
            .fetch_add(nodes as u64, Ordering::Relaxed);
        self.tree_solo_propose_micros
            .fetch_add(Self::millis_to_micros(propose_ms), Ordering::Relaxed);
        self.tree_solo_verify_micros
            .fetch_add(Self::millis_to_micros(verify_ms), Ordering::Relaxed);
        self.tree_solo_verify_forward_micros
            .fetch_add(Self::millis_to_micros(verify_forward_ms), Ordering::Relaxed);
        self.tree_solo_verify_eval_micros
            .fetch_add(Self::millis_to_micros(verify_eval_ms), Ordering::Relaxed);
    }

    pub fn record_solo_tree_commit(&self, commit_ms: f64) {
        self.tree_solo_commit_micros
            .fetch_add(Self::millis_to_micros(commit_ms), Ordering::Relaxed);
    }

    pub fn record_multi_tree_verify(
        &self,
        lanes: usize,
        nodes: usize,
        propose_ms: f64,
        verify_ms: f64,
    ) {
        let propose_us = Self::millis_to_micros(propose_ms);
        let verify_us = Self::millis_to_micros(verify_ms);
        self.tree_multi_cycles.fetch_add(1, Ordering::Relaxed);
        self.tree_multi_lanes
            .fetch_add(lanes as u64, Ordering::Relaxed);
        self.tree_multi_nodes
            .fetch_add(nodes as u64, Ordering::Relaxed);
        self.tree_multi_propose_micros
            .fetch_add(propose_us, Ordering::Relaxed);
        self.tree_multi_verify_micros
            .fetch_add(verify_us, Ordering::Relaxed);
        match lanes {
            2 => {
                self.tree_multi2_cycles.fetch_add(1, Ordering::Relaxed);
                self.tree_multi2_nodes
                    .fetch_add(nodes as u64, Ordering::Relaxed);
                self.tree_multi2_verify_micros
                    .fetch_add(verify_us, Ordering::Relaxed);
            }
            3 => {
                self.tree_multi3_cycles.fetch_add(1, Ordering::Relaxed);
                self.tree_multi3_nodes
                    .fetch_add(nodes as u64, Ordering::Relaxed);
                self.tree_multi3_verify_micros
                    .fetch_add(verify_us, Ordering::Relaxed);
            }
            4 => {
                self.tree_multi4_cycles.fetch_add(1, Ordering::Relaxed);
                self.tree_multi4_nodes
                    .fetch_add(nodes as u64, Ordering::Relaxed);
                self.tree_multi4_verify_micros
                    .fetch_add(verify_us, Ordering::Relaxed);
            }
            5.. => {
                self.tree_multi_wide_cycles.fetch_add(1, Ordering::Relaxed);
                self.tree_multi_wide_nodes
                    .fetch_add(nodes as u64, Ordering::Relaxed);
                self.tree_multi_wide_verify_micros
                    .fetch_add(verify_us, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    pub fn record_multi_tree_commit(&self, commit_ms: f64) {
        self.tree_multi_commit_micros
            .fetch_add(Self::millis_to_micros(commit_ms), Ordering::Relaxed);
    }

    pub fn record_multi_tree_accepted(&self, lanes: usize, accepted: usize) {
        let accepted = accepted as u64;
        self.tree_multi_accepted
            .fetch_add(accepted, Ordering::Relaxed);
        match lanes {
            2 => self
                .tree_multi2_accepted
                .fetch_add(accepted, Ordering::Relaxed),
            3 => self
                .tree_multi3_accepted
                .fetch_add(accepted, Ordering::Relaxed),
            4 => self
                .tree_multi4_accepted
                .fetch_add(accepted, Ordering::Relaxed),
            5.. => self
                .tree_multi_wide_accepted
                .fetch_add(accepted, Ordering::Relaxed),
            _ => 0,
        };
    }

    pub fn record_multi_tree_verify_forward(&self, forward_ms: f64) {
        self.tree_multi_verify_forward_micros
            .fetch_add(Self::millis_to_micros(forward_ms), Ordering::Relaxed);
    }

    pub fn record_multi_tree_verify_eval(&self, elapsed: std::time::Duration) {
        self.tree_multi_verify_eval_micros
            .fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
    }

    /// Mirror the block allocator's cumulative prefix-cache eviction count,
    /// staying monotonic across SSD-KV pool rebuilds where a fresh allocator
    /// resets its raw eviction counter to 0.
    pub fn sync_prefix_cache_evictions(&self, blocks: u64) {
        let mut state = self
            .prefix_cache_eviction_state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if blocks < state.1 {
            state.0 = state.0.saturating_add(state.1);
        }
        state.1 = blocks;
        self.prefix_cache_evicted_blocks
            .store(state.0.saturating_add(blocks), Ordering::Relaxed);
    }

    pub fn record_tree_commit_wait(&self, elapsed: std::time::Duration) {
        self.tree_commit_wait_calls.fetch_add(1, Ordering::Relaxed);
        self.tree_commit_wait_micros
            .fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
    }

    pub fn record_tree_ple(&self, elapsed: std::time::Duration) {
        self.tree_ple_calls.fetch_add(1, Ordering::Relaxed);
        self.tree_ple_micros
            .fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
    }

    /// Each since-load counter a prefill pass moves, with its prefill share.
    pub fn prefill_shares(&self) -> [(&AtomicU64, &AtomicU64); 6] {
        [
            (&self.fill_calls, &self.prefill_fill_calls),
            (&self.fill_micros, &self.prefill_fill_micros),
            (&self.fill_read_bytes, &self.prefill_fill_read_bytes),
            (&self.slot_misses, &self.prefill_slot_misses),
            (&self.bytes_read, &self.prefill_bytes_read),
            (&self.route_replays, &self.prefill_route_replays),
        ]
    }

    pub fn set_fallback(&self, fallback: Fallback) {
        *self.fallback.lock().unwrap_or_else(|p| p.into_inner()) = Some(fallback);
    }

    pub fn clear_fallback(&self) {
        *self.fallback.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    pub fn fallback(&self) -> Option<Fallback> {
        self.fallback
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub fn residency(&self) -> Residency {
        if self.direct.load(Ordering::Acquire) {
            return Residency::Direct;
        }
        match self.fallback() {
            Some(Fallback::LoadGate { .. }) => Residency::HostGate,
            Some(Fallback::StorePlan { .. }) => Residency::StorePlan,
            None => Residency::Rows,
        }
    }

    pub fn store(&self, plan: &super::memory::Plan) {
        self.direct.store(plan.direct, Ordering::Release);
        self.direct_bytes
            .store(plan.direct_bytes, Ordering::Release);
        self.direct_layers
            .store(plan.direct_layers as u64, Ordering::Release);
        if !plan.direct {
            self.direct_filled_layers.store(0, Ordering::Release);
            self.direct_fill_in_progress.store(false, Ordering::Release);
        }
        self.weight_budget.store(plan.budget, Ordering::Release);
        self.partial_expert_slots
            .store(plan.partial_expert_slots as u64, Ordering::Release);
        self.bank_budget.store(plan.bank_budget, Ordering::Release);
        self.live_non_reclaimable
            .store(plan.live_non_reclaimable, Ordering::Release);
        let host = plan.host.unwrap_or_default();
        self.host_wired.store(host.wired, Ordering::Release);
        self.host_compressor
            .store(host.compressor, Ordering::Release);
        self.host_anonymous.store(host.anonymous, Ordering::Release);
        self.host_purgeable.store(host.purgeable, Ordering::Release);
        self.anonymous_need
            .store(plan.anonymous_need, Ordering::Release);
        self.self_mlx_bytes
            .store(plan.self_mlx_bytes, Ordering::Release);
    }
}
