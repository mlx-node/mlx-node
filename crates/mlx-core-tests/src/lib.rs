//! Helpers shared by the out-of-crate `mlx-core` test suites in `tests/`.

use std::path::{Path, PathBuf};

/// `crates/mlx-core/tests/fixtures/<relative>`, spelled exactly as the
/// in-crate tests spelled it (no `..`): some tests key cache entries on the
/// path string.
pub fn fixture(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/ directory")
        .join("mlx-core/tests/fixtures")
        .join(relative)
}
