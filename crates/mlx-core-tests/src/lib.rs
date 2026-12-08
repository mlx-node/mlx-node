//! Helpers shared by the out-of-crate `mlx-core` test suites in `tests/`.

use std::path::{Path, PathBuf};

/// `crates/mlx-core` directory, spelled without `..` so tests keying cache
/// entries or golden paths on `CARGO_MANIFEST_DIR` see the exact same path
/// they saw when they lived inside `crates/mlx-core/src`.
pub fn mlx_core_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/ directory")
        .join("mlx-core")
}

/// `crates/mlx-core/tests/fixtures/<relative>`, spelled exactly as the
/// in-crate tests spelled it (no `..`): some tests key cache entries on the
/// path string.
pub fn fixture(relative: &str) -> PathBuf {
    mlx_core_dir().join("tests/fixtures").join(relative)
}
