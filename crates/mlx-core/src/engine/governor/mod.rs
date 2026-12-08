//! One process memory governor for the qwen3_5 dense and MoE models, after
//! Splash `MemoryGovernor` and `MemoryLedger`.

use std::sync::{Arc, OnceLock};

pub mod allocate;
#[allow(clippy::module_inception)]
pub mod governor;
pub mod host;
pub mod ledger;
pub mod metrics;
pub mod monitor;
#[cfg(not(feature = "test-hooks"))]
mod oom;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod oom;
pub mod status;
pub mod wait;

pub use oom::is_gpu_out_of_memory;
pub(crate) use oom::metal_out_of_memory;

/// The one governor of the process: one Metal device, one MLX allocator.
pub fn governor() -> &'static governor::Governor {
    static GOVERNOR: OnceLock<governor::Governor> = OnceLock::new();
    GOVERNOR.get_or_init(|| governor::Governor::new(Arc::new(governor::SystemIo::new())))
}
