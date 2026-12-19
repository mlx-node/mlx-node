//! Zero-overhead static-dispatch kernel facades for `mlx-core`.
//!
//! Model and layer code calls backend-neutral helpers here instead of branching
//! directly on Metal vs CUDA FFI pairs. Every wrapper dispatches via
//! `#[inline]` `match crate::accelerator::active_backend()` with zero heap
//! allocations and returns `Result<Option<T>>` (`Ok(Some(v))` = kernel ran,
//! `Ok(None)` = unsupported backend/shape/dtype decline, `Err(e)` = fail-closed
//! execution error).

#[cfg(not(feature = "test-hooks"))]
pub(crate) mod attention;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod attention;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod dflash2;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dflash2;
pub mod gdn;
pub mod hy4;
pub mod inkling2;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod kv;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod kv;
pub mod linear;
pub mod nemochonk;
pub mod qwen4;
pub mod sym8;
