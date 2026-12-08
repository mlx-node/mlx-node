//! Content-keyed DFlash2 turn states shared by the dense and MoE Qwen3.5
//! targets.

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod disk;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod disk;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod migrate;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod migrate;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod paged;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged;
pub mod plan;
pub mod replay;
pub mod store;
// The offline ledger has no runtime producer.
#[cfg(not(feature = "test-hooks"))]
#[expect(dead_code)]
pub(crate) mod trace;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod trace;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod write_behind;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod write_behind;
