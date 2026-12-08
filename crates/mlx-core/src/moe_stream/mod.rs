//! Routed-expert streaming from GGUF shards on SSD: shard descriptors, a
//! persistent `pread` pool, and the CPU repack of MXFP4 extents straight into
//! expert bank slots. Family-neutral; the bank and the stores live with their
//! callers.

pub mod bank;
pub mod budget;
pub mod cache;
pub mod directory;
pub mod io;
pub mod repack;
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(not(test), allow(dead_code))]
#[doc(hidden)]
pub mod replay;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod row_io;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod row_io;
