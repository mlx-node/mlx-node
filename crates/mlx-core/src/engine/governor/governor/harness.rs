use std::sync::{Arc, Mutex};

use super::super::host::{HostMemory, Pressure, spare_reserve_bytes};
use super::super::ledger::{
    ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, NeedTiming, ReachClass, Stage, Taken, UnitKey,
    Victim, VictimQuery, VictimSource,
};
use super::*;

pub const G: u64 = 1 << 30;
pub const PHYSICAL: u64 = 32 * G;

pub fn pool_growth_lock() -> &'static Mutex<()> {
    crate::cache_limit::pool_growth_lock()
}

pub struct FakeState {
    pub stats: MemoryStats,
    pub host: HostSample,
    pub now: f64,
    pub sleeps: u32,
    pub mlx_limit: u64,
    pub limits: Vec<u64>,
    pub physical: u64,
    pub phys_footprint: Option<u64>,
    pub iogpu_wired_limit: Option<u64>,
    /// Runs at every sleep, after the clock moved.
    pub on_sleep: Option<Box<dyn FnMut(&mut FakeState) + Send>>,
    /// Runs once, at the next stats read, after the sample was taken.
    pub after_stats: Option<Box<dyn FnOnce(&mut FakeState) + Send>>,
}

/// Counters, host and clock set by the test; a clear empties the cache, a
/// sleep moves the clock.
pub struct FakeIo {
    pub state: Mutex<FakeState>,
}

impl FakeIo {
    pub fn new(stats: MemoryStats, host: HostSample) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(FakeState {
                stats,
                host,
                now: 0.0,
                sleeps: 0,
                mlx_limit: 50 * G,
                limits: Vec::new(),
                physical: PHYSICAL,
                phys_footprint: None,
                iogpu_wired_limit: None,
                on_sleep: None,
                after_stats: None,
            }),
        })
    }

    pub fn with<R>(&self, f: impl FnOnce(&mut FakeState) -> R) -> R {
        f(&mut self.state.lock().unwrap())
    }
}

impl GovernorIo for FakeIo {
    fn stats(&self) -> MemoryStats {
        self.with(|state| {
            let sample = state.stats;
            if let Some(hook) = state.after_stats.take() {
                hook(state);
            }
            sample
        })
    }

    fn host(&self) -> HostSample {
        self.with(|state| state.host)
    }

    fn now(&self) -> f64 {
        self.with(|state| state.now)
    }

    fn sleep(&self, seconds: f64) {
        self.with(|state| {
            state.sleeps += 1;
            state.now += seconds;
            if let Some(mut hook) = state.on_sleep.take() {
                hook(state);
                state.on_sleep = Some(hook);
            }
        });
    }

    fn clear_cache(&self) {
        self.with(|state| state.stats.cache = 0);
    }

    fn set_memory_limit(&self, bytes: u64) -> u64 {
        self.with(|state| {
            state.limits.push(bytes);
            std::mem::replace(&mut state.mlx_limit, bytes)
        })
    }

    fn physical_memory(&self) -> u64 {
        self.with(|state| state.physical)
    }

    fn phys_footprint(&self) -> Option<u64> {
        self.with(|state| state.phys_footprint)
    }

    fn iogpu_wired_limit(&self) -> Option<u64> {
        self.with(|state| state.iogpu_wired_limit)
    }
}

/// A measured host whose headroom above the spare reserve is `headroom`.
pub fn host(headroom: u64, pressure: Pressure) -> HostSample {
    let spare = spare_reserve_bytes(PHYSICAL) + headroom;
    HostSample {
        memory: Some(HostMemory {
            available: spare,
            spare,
        }),
        pressure: Some(pressure),
    }
}

pub fn stats(active: u64) -> MemoryStats {
    MemoryStats {
        active,
        pools: 0,
        cache: 0,
    }
}

pub fn model(hard_budget: u64, untracked: u64) -> ModelRegistration {
    ModelRegistration {
        model_id: 7,
        hard_budget,
        untracked,
        page_bytes: G / 4,
    }
}

/// A model registered on a governor of its own whose limit is 0: every
/// reservation inside its claims' scope is refused.
pub fn refusing_registration() -> ModelGuard<'static> {
    let io = FakeIo::new(stats(0), host(32 * G, Pressure::Normal));
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
    governor.register_model(model(0, 0)).expect("register")
}

/// Records a refusal of one byte on the scope's claim, as a refused pool
/// grow does.
pub fn refuse_one_byte(guard: &ModelGuard<'static>) {
    assert_eq!(
        guard.governor().try_reserve(1).err(),
        Some(Failure::EngineBudget)
    );
}

pub fn lane(cls: ClaimClass, request_id: u64, completed_tokens: u64) -> ClaimSpec {
    ClaimSpec {
        cls,
        request_id,
        rank: ClaimRank {
            priority: 1,
            decoding: false,
            completed_tokens,
            earliness: u64::MAX - request_id,
        },
        reach: ReachClass::InUse,
        timing: NeedTiming::CanWait,
    }
}

/// FreeNow units in order; a take removes the head and frees its bytes.
pub struct Units {
    pub units: Vec<Victim>,
}

impl Units {
    pub fn new(count: u64, bytes: u64) -> Self {
        Self {
            units: (0..count)
                .map(|at| Victim {
                    key: UnitKey::Store(at),
                    stamp: at,
                    bytes,
                    pages: 0,
                    stage: Stage::FreeNow,
                    later: false,
                })
                .collect(),
        }
    }
}

impl VictimSource for Units {
    fn units(&self, _query: &VictimQuery) -> Vec<Victim> {
        self.units.clone()
    }

    fn take(&mut self, _query: &VictimQuery, victim: &Victim) -> Taken {
        let at = self
            .units
            .iter()
            .position(|unit| unit.key == victim.key)
            .expect("taken unit is listed");
        let unit = self.units.remove(at);
        Taken {
            outcome: FreeOutcome::Met,
            now_bytes: unit.bytes,
            later_bytes: 0,
            pages: 0,
        }
    }
}
