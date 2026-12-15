//! The governor's status (Splash `MemoryStatusReporter` and `/status`
//! `memory_governor`), read from the governor alone: it never waits on a
//! model thread.

use napi_derive::napi;

use super::governor::{
    Counters, DFlash2DiskStatus, DFlash2StateStatus, Governor, GovernorSnapshot,
    ResourceWaitStatus, SchedulerStatus,
};
use super::metrics::{GAP_CAUSES, Metrics, TtftPart};
use crate::engine::latency::LatencyStats;
use crate::engine::scheduler::DECODE_GAP_MS;

#[derive(Clone, Debug, PartialEq)]
pub struct GovernorStatus {
    pub snapshot: GovernorSnapshot,
    pub waits: ResourceWaitStatus,
    pub counters: Counters,
    pub(crate) metrics: Metrics,
    pub decisions: Vec<String>,
    pub scheduler: Vec<SchedulerStatus>,
    pub dflash2_states: DFlash2StateStatus,
}

/// `None` while no model is registered.
pub fn status(governor: &Governor) -> Option<GovernorStatus> {
    if governor.registered_models() == 0 {
        return None;
    }
    Some(GovernorStatus {
        snapshot: governor.snapshot(),
        waits: governor.resource_waits(),
        counters: governor.counters(),
        metrics: governor.metrics(),
        decisions: governor.decisions(),
        scheduler: governor.schedulers(),
        dflash2_states: governor.dflash2_states(),
    })
}

#[napi(object)]
pub struct MemoryGovernorHost {
    pub measured: bool,
    pub available: f64,
    pub spare: f64,
    pub spare_reserve: f64,
    pub headroom: f64,
    pub system_pressure: String,
    pub growth_allowed: bool,
}

#[napi(object)]
pub struct MemoryGovernorAccount {
    pub name: String,
    pub current: f64,
}

#[napi(object)]
pub struct MemoryGovernorOwed {
    pub bytes: f64,
    pub transfers: f64,
}

#[napi(object)]
pub struct MemoryGovernorClaims {
    pub waiting: u32,
    pub bytes: f64,
    pub oldest_ms: f64,
}

#[napi(object)]
pub struct MemoryGovernorResourceWaits {
    pub memory: u32,
    pub concurrency: u32,
    pub suspended: u32,
    pub draining: bool,
    pub held_behind_refusal: u32,
    pub oldest_ms: f64,
}

#[napi(object)]
pub struct MemoryGovernorCounters {
    pub replans: f64,
    pub resource_suspensions: f64,
    pub resource_resumptions: f64,
    pub resource_timeouts: f64,
    pub capacity_exhausted: f64,
    pub metal_out_of_memory: f64,
    pub publications_refused: f64,
}

/// Milliseconds by Splash `TtftPart`, summed over the requests' first
/// tokens; Rest is never accumulated.
#[napi(object)]
pub struct MemoryGovernorTtftParts {
    pub own_prefill: f64,
    pub claim_wait: f64,
    pub decode: f64,
    pub other_prefill: f64,
}

#[napi(object)]
pub struct MemoryGovernorGapCause {
    pub gaps: f64,
    pub ms: f64,
}

/// Decode gaps past 500 ms by Splash `GapCause`.
#[napi(object)]
pub struct MemoryGovernorGapCauses {
    pub prefill_unit: MemoryGovernorGapCause,
    pub claim_wait: MemoryGovernorGapCause,
    pub ssd_read: MemoryGovernorGapCause,
    pub pool_release: MemoryGovernorGapCause,
    pub replan: MemoryGovernorGapCause,
    pub other: MemoryGovernorGapCause,
    pub prefill_ms: f64,
}

/// Every gap between two token events of a lane, as log-2 bucket bounds.
#[napi(object)]
pub struct MemoryGovernorGapLatency {
    pub p50: f64,
    pub p99: f64,
    pub max: f64,
}

/// Splash `LatencyStats` in milliseconds.
#[napi(object)]
pub struct MemoryGovernorLatency {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub total: f64,
    pub samples: f64,
}

impl From<LatencyStats> for MemoryGovernorLatency {
    fn from(stats: LatencyStats) -> Self {
        Self {
            p50: stats.p50_ms,
            p95: stats.p95_ms,
            p99: stats.p99_ms,
            max: stats.max_ms,
            total: stats.total_ms,
            samples: stats.samples as f64,
        }
    }
}

/// One model's scheduler (Splash `Status.cpp` `writeScheduler`).
#[napi(object)]
pub struct MemoryGovernorScheduler {
    /// The model's `governorModelId` in its context limits.
    pub model_id: f64,
    pub queued: f64,
    pub waiting_resources: f64,
    pub waiting_prefix: f64,
    pub prefilling: f64,
    pub decoding: f64,
    pub prefill_batches: f64,
    pub prefill_rows: f64,
    pub decode_batches: f64,
    /// Decode batches of width `index + 1`.
    pub decode_batches_by_width: Vec<f64>,
    pub decode_gap_target_ms: f64,
    pub contended_prefill_ms: MemoryGovernorLatency,
    pub prefill_units: f64,
    pub bound_cuts: f64,
    pub replans: f64,
}

impl From<SchedulerStatus> for MemoryGovernorScheduler {
    fn from(status: SchedulerStatus) -> Self {
        let SchedulerStatus {
            model_id,
            counters,
            replans,
        } = status;
        Self {
            model_id: model_id as f64,
            queued: counters.queued as f64,
            waiting_resources: counters.waiting_resources as f64,
            waiting_prefix: counters.waiting_prefix as f64,
            prefilling: counters.prefilling as f64,
            decoding: counters.decoding as f64,
            prefill_batches: counters.prefill_batches as f64,
            prefill_rows: counters.prefill_rows as f64,
            decode_batches: counters.decode_batches as f64,
            decode_batches_by_width: counters
                .decode_batches_by_width
                .iter()
                .map(|&batches| batches as f64)
                .collect(),
            decode_gap_target_ms: DECODE_GAP_MS,
            contended_prefill_ms: counters.contended_prefill.into(),
            prefill_units: counters.prefill_units as f64,
            bound_cuts: counters.bound_cuts as f64,
            replans: replans as f64,
        }
    }
}

/// The DFlash2 states of the registered models, summed (Splash `Engine`
/// state counters, `lazyJunctions`, and the state cache's snapshot).
#[napi(object)]
pub struct MemoryGovernorDFlash2States {
    pub checkpoint_publications: f64,
    pub replay_state_publications: f64,
    pub junction_materializations: f64,
    pub checkpoint_publication_failures: f64,
    pub replay_state_publication_failures: f64,
    pub junction_materialization_failures: f64,
    pub deduplicated_state_publications: f64,
    pub recycled_state_publications: f64,
    pub checkpoint_retirements: f64,
    pub lazy_junctions: f64,
    pub checkpoint_evictions: f64,
    pub evictions: f64,
    pub entries: f64,
    pub bytes: f64,
    pub checkpoint_entries: f64,
    pub checkpoint_bytes: f64,
    pub in_use: f64,
    pub disk_entries: f64,
    pub disk_bytes: f64,
    pub offloads: f64,
    pub offload_failures: f64,
    pub invalidations: f64,
    pub disk_promotions: f64,
    pub disk_promotions_skipped: f64,
    pub disk_state_publications: f64,
    pub disk: MemoryGovernorDFlash2Disk,
}

/// Splash `WriteBehindSnapshot`.
#[napi(object)]
pub struct MemoryGovernorWriteBehind {
    pub waiting: f64,
    pub durable: f64,
    pub unneeded: f64,
    pub refused: f64,
}

/// The SSD tier of the models' DFlash2 states (Splash `/status` `disk`):
/// `persistent`, `temp` or `off` (the most lasting over the models), its
/// limit and the bytes of the caches nobody holds under its root, the
/// states taken back at load, and the write-behind.
#[napi(object)]
pub struct MemoryGovernorDFlash2Disk {
    pub mode: String,
    pub limit_bytes: f64,
    pub held_bytes: f64,
    pub taken_back: f64,
    pub write_behind: MemoryGovernorWriteBehind,
}

impl From<DFlash2DiskStatus> for MemoryGovernorDFlash2Disk {
    fn from(disk: DFlash2DiskStatus) -> Self {
        Self {
            mode: disk.mode.name().to_string(),
            limit_bytes: disk.limit_bytes as f64,
            held_bytes: disk.held_bytes as f64,
            taken_back: disk.taken_back as f64,
            write_behind: MemoryGovernorWriteBehind {
                waiting: disk.write_behind_waiting as f64,
                durable: disk.write_behind_durable as f64,
                unneeded: disk.write_behind_unneeded as f64,
                refused: disk.write_behind_refused as f64,
            },
        }
    }
}

impl From<DFlash2StateStatus> for MemoryGovernorDFlash2States {
    fn from(states: DFlash2StateStatus) -> Self {
        Self {
            checkpoint_publications: states.checkpoint_publications as f64,
            replay_state_publications: states.replay_state_publications as f64,
            junction_materializations: states.junction_materializations as f64,
            checkpoint_publication_failures: states.checkpoint_publication_failures as f64,
            replay_state_publication_failures: states.replay_state_publication_failures as f64,
            junction_materialization_failures: states.junction_materialization_failures as f64,
            deduplicated_state_publications: states.deduplicated_state_publications as f64,
            recycled_state_publications: states.recycled_state_publications as f64,
            checkpoint_retirements: states.checkpoint_retirements as f64,
            lazy_junctions: states.lazy_junctions as f64,
            checkpoint_evictions: states.checkpoint_evictions as f64,
            evictions: states.evictions as f64,
            entries: states.entries as f64,
            bytes: states.bytes as f64,
            checkpoint_entries: states.checkpoint_entries as f64,
            checkpoint_bytes: states.checkpoint_bytes as f64,
            in_use: states.in_use as f64,
            disk_entries: states.disk_entries as f64,
            disk_bytes: states.disk_bytes as f64,
            offloads: states.offloads as f64,
            offload_failures: states.offload_failures as f64,
            invalidations: states.invalidations as f64,
            disk_promotions: states.disk_promotions as f64,
            disk_promotions_skipped: states.disk_promotions_skipped as f64,
            disk_state_publications: states.disk_state_publications as f64,
            disk: states.disk.into(),
        }
    }
}

#[napi(object)]
pub struct MemoryGovernorStatus {
    pub limit: f64,
    pub charged: f64,
    pub headroom: f64,
    /// `critical`, `warning` (also while the host is in its band) or
    /// `normal`.
    pub pressure: String,
    pub denied_reservations: f64,
    pub host: MemoryGovernorHost,
    pub accounts: Vec<MemoryGovernorAccount>,
    pub owed: MemoryGovernorOwed,
    pub claims: MemoryGovernorClaims,
    pub resource_waits: MemoryGovernorResourceWaits,
    pub counters: MemoryGovernorCounters,
    pub ttft_parts_ms: MemoryGovernorTtftParts,
    pub decode_gap_causes: MemoryGovernorGapCauses,
    pub decode_gap_ms: MemoryGovernorGapLatency,
    /// The last 64 decision-log lines, oldest first.
    pub decisions: Vec<String>,
    /// One per model whose scheduler registered.
    pub scheduler: Vec<MemoryGovernorScheduler>,
    pub dflash2_states: MemoryGovernorDFlash2States,
}

impl From<GovernorStatus> for MemoryGovernorStatus {
    fn from(status: GovernorStatus) -> Self {
        let GovernorStatus {
            snapshot,
            waits,
            counters,
            metrics,
            decisions,
            scheduler,
            dflash2_states,
        } = status;
        let ledger = &snapshot.ledger;
        let cause = |at: usize| MemoryGovernorGapCause {
            gaps: metrics.gaps[at] as f64,
            ms: metrics.gap_seconds[at] * 1000.0,
        };
        let part = |part: TtftPart| metrics.ttft_parts[part as usize] * 1000.0;
        debug_assert_eq!(GAP_CAUSES, 6);
        Self {
            limit: snapshot.limit as f64,
            charged: snapshot.charged as f64,
            headroom: snapshot.headroom as f64,
            pressure: snapshot.pressure.name().to_string(),
            denied_reservations: snapshot.denied_reservations as f64,
            host: MemoryGovernorHost {
                measured: snapshot.host.measured,
                available: snapshot.host.available as f64,
                spare: snapshot.host.spare as f64,
                spare_reserve: snapshot.host.spare_reserve as f64,
                headroom: snapshot.host.headroom as f64,
                system_pressure: snapshot.host.system_pressure.name().to_string(),
                growth_allowed: snapshot.host.growth_allowed,
            },
            accounts: ledger
                .accounts
                .iter()
                .map(|row| MemoryGovernorAccount {
                    name: row.name.clone(),
                    current: row.bytes as f64,
                })
                .collect(),
            owed: MemoryGovernorOwed {
                bytes: ledger.owed_bytes as f64,
                transfers: 0.0,
            },
            claims: MemoryGovernorClaims {
                waiting: ledger.claims_waiting,
                bytes: ledger.claims_bytes as f64,
                oldest_ms: ledger.oldest_waiting_ms,
            },
            resource_waits: MemoryGovernorResourceWaits {
                memory: waits.memory,
                concurrency: waits.concurrency,
                suspended: waits.suspended,
                draining: waits.draining,
                held_behind_refusal: waits.held_behind_refusal,
                oldest_ms: waits.oldest_ms,
            },
            counters: MemoryGovernorCounters {
                replans: counters.replans as f64,
                resource_suspensions: counters.resource_suspensions as f64,
                resource_resumptions: counters.resource_resumptions as f64,
                resource_timeouts: counters.resource_timeouts as f64,
                capacity_exhausted: counters.capacity_exhausted as f64,
                metal_out_of_memory: counters.metal_out_of_memory as f64,
                publications_refused: counters.publications_refused as f64,
            },
            ttft_parts_ms: MemoryGovernorTtftParts {
                own_prefill: part(TtftPart::OwnPrefill),
                claim_wait: part(TtftPart::ClaimWait),
                decode: part(TtftPart::Decode),
                other_prefill: part(TtftPart::OtherPrefill),
            },
            decode_gap_causes: MemoryGovernorGapCauses {
                prefill_unit: cause(0),
                claim_wait: cause(1),
                ssd_read: cause(2),
                pool_release: cause(3),
                replan: cause(4),
                other: cause(5),
                prefill_ms: metrics.gap_prefill_seconds * 1000.0,
            },
            decode_gap_ms: MemoryGovernorGapLatency {
                p50: metrics.gap_histogram.quantile_ms(0.5),
                p99: metrics.gap_histogram.quantile_ms(0.99),
                max: metrics.gap_histogram.maximum_ms(),
            },
            decisions,
            scheduler: scheduler
                .into_iter()
                .map(MemoryGovernorScheduler::from)
                .collect(),
            dflash2_states: dflash2_states.into(),
        }
    }
}

/// The memory governor's status (Splash `/status` `memory_governor`), or
/// `null` while no model is registered with it. It reads the governor
/// alone and never waits for a model thread.
#[napi]
pub fn memory_governor_status() -> Option<MemoryGovernorStatus> {
    status(super::governor()).map(MemoryGovernorStatus::from)
}

/// Narrow counter-only snapshot of the process memory governor for
/// per-turn delta accounting. Reads only governor counters and the
/// state-tier summary without host/process syscalls or cloning decision logs.
#[napi(object)]
#[derive(Clone, Debug, PartialEq)]
pub struct TurnGovernorCounters {
    pub replans: f64,
    pub resource_suspensions: f64,
    pub resource_timeouts: f64,
    pub denied_reservations: f64,
    pub metal_out_of_memory: f64,
    pub publications_refused: f64,
    /// `'persistent' | 'temp' | 'off'` (same string encoding as `MemoryGovernorDFlash2Disk.mode`).
    pub dflash2_disk: String,
    pub dflash2_disk_publications: f64,
}

/// `None` while no model is registered.
pub fn turn_counters(governor: &Governor) -> Option<TurnGovernorCounters> {
    if governor.registered_models() == 0 {
        return None;
    }
    let (counters, denied_reservations, dflash2_states) = governor.turn_counters_snapshot();
    Some(TurnGovernorCounters {
        replans: counters.replans as f64,
        resource_suspensions: counters.resource_suspensions as f64,
        resource_timeouts: counters.resource_timeouts as f64,
        denied_reservations: denied_reservations as f64,
        metal_out_of_memory: counters.metal_out_of_memory as f64,
        publications_refused: counters.publications_refused as f64,
        dflash2_disk: dflash2_states.disk.mode.name().to_string(),
        dflash2_disk_publications: dflash2_states.disk_state_publications as f64,
    })
}

/// Narrow, zero-syscall counter snapshot of the process memory governor for
/// per-turn delta accounting, or `null` while no model is registered with it.
#[napi]
pub fn memory_governor_counters() -> Option<TurnGovernorCounters> {
    turn_counters(super::governor())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::engine::governor::governor::harness::{FakeIo, G, host, lane, model, stats};
    use crate::engine::governor::governor::{
        DiskMode, GovernorIo, HostSample, MemoryStats, ModelRegistration, Scope,
    };
    use crate::engine::governor::host::Pressure;
    use crate::engine::governor::ledger::ClaimClass;

    struct CountingIo {
        inner: Arc<FakeIo>,
        calls: Arc<AtomicUsize>,
    }

    impl CountingIo {
        fn new(inner: Arc<FakeIo>) -> (Arc<Self>, Arc<AtomicUsize>) {
            let calls = Arc::new(AtomicUsize::new(0));
            (
                Arc::new(Self {
                    inner,
                    calls: Arc::clone(&calls),
                }),
                calls,
            )
        }
    }

    impl GovernorIo for CountingIo {
        fn stats(&self) -> MemoryStats {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.stats()
        }

        fn host(&self) -> HostSample {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.host()
        }

        fn now(&self) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.now()
        }

        fn sleep(&self, seconds: f64) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.sleep(seconds);
        }

        fn clear_cache(&self) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.clear_cache();
        }

        fn set_memory_limit(&self, bytes: u64) -> u64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.set_memory_limit(bytes)
        }

        fn physical_memory(&self) -> u64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.physical_memory()
        }

        fn phys_footprint(&self) -> Option<u64> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.phys_footprint()
        }

        fn iogpu_wired_limit(&self) -> Option<u64> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.iogpu_wired_limit()
        }
    }

    #[test]
    fn turn_counters_is_none_without_models_and_matches_status_with_zero_io() {
        let fake = FakeIo::new(stats(6 * G), host(32 * G, Pressure::Normal));
        let (io, io_calls) = CountingIo::new(fake);
        let governor = Governor::new(io);

        // No registered models -> None, zero IO calls.
        io_calls.store(0, Ordering::Relaxed);
        assert!(turn_counters(&governor).is_none());
        assert_eq!(io_calls.load(Ordering::Relaxed), 0);
        if crate::engine::governor::governor().registered_models() == 0 {
            assert!(memory_governor_counters().is_none());
        }

        // Register two models and populate every tracked counter.
        let _reg_a = governor
            .register_model(ModelRegistration {
                model_id: 7,
                ..model(16 * G, 0)
            })
            .expect("register model 7");
        let _reg_b = governor
            .register_model(ModelRegistration {
                model_id: 8,
                ..model(16 * G, 0)
            })
            .expect("register model 8");

        governor.publish_waits(7, ResourceWaitStatus::default(), 3);
        governor.publish_waits(8, ResourceWaitStatus::default(), 4);
        governor.lane_suspended(7, 1.0, None);
        governor.lane_suspended(8, 2.0, None);
        governor.resource_timed_out();
        governor.resource_timed_out();
        governor.resource_timed_out();
        governor.publication_refused(7);
        governor.publication_refused(7);
        governor.publication_refused(8);
        governor.note_gpu_oom(7);
        assert!(governor.take_gpu_oom(7));
        {
            let claim = governor.open(lane(ClaimClass::Growth, 1, 0), 7);
            let _scope = Scope::enter(claim.claim());
            assert!(governor.try_reserve(100 * G).is_err());
        }
        governor.publish_dflash2_states(
            7,
            DFlash2StateStatus {
                disk_state_publications: 5,
                disk: DFlash2DiskStatus {
                    mode: DiskMode::Temp,
                    ..DFlash2DiskStatus::default()
                },
                ..DFlash2StateStatus::default()
            },
        );
        governor.publish_dflash2_states(
            8,
            DFlash2StateStatus {
                disk_state_publications: 9,
                disk: DFlash2DiskStatus {
                    mode: DiskMode::Persistent,
                    ..DFlash2DiskStatus::default()
                },
                ..DFlash2StateStatus::default()
            },
        );

        // `turn_counters` must perform ZERO GovernorIo calls (no host/process syscalls).
        io_calls.store(0, Ordering::Relaxed);
        let narrow = turn_counters(&governor).expect("registered models produce counters");
        assert_eq!(
            io_calls.load(Ordering::Relaxed),
            0,
            "turn_counters must not invoke any GovernorIo methods"
        );

        // Compare every field against the full `MemoryGovernorStatus` (which DOES call IO).
        let full = MemoryGovernorStatus::from(status(&governor).expect("full status"));
        assert!(
            io_calls.load(Ordering::Relaxed) > 0,
            "sanity check: full status should invoke GovernorIo"
        );

        assert_eq!(narrow.replans, full.counters.replans);
        assert_eq!(narrow.replans, 7.0);
        assert_eq!(
            narrow.resource_suspensions,
            full.counters.resource_suspensions
        );
        assert_eq!(narrow.resource_suspensions, 2.0);
        assert_eq!(narrow.resource_timeouts, full.counters.resource_timeouts);
        assert_eq!(narrow.resource_timeouts, 3.0);
        assert_eq!(narrow.denied_reservations, full.denied_reservations);
        assert_eq!(narrow.denied_reservations, 1.0);
        assert_eq!(
            narrow.metal_out_of_memory,
            full.counters.metal_out_of_memory
        );
        assert_eq!(narrow.metal_out_of_memory, 1.0);
        assert_eq!(
            narrow.publications_refused,
            full.counters.publications_refused
        );
        assert_eq!(narrow.publications_refused, 3.0);
        assert_eq!(narrow.dflash2_disk, full.dflash2_states.disk.mode);
        assert_eq!(narrow.dflash2_disk, "persistent");
        assert_eq!(
            narrow.dflash2_disk_publications,
            full.dflash2_states.disk_state_publications
        );
        assert_eq!(narrow.dflash2_disk_publications, 14.0);
    }
}
