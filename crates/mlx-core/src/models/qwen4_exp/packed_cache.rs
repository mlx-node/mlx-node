//! One-release cleanup for retired Flash Next weight packs. Direct GGUF
//! residency never creates these directories; only exact legacy names under
//! the old cache root are eligible, and removal is best-effort.
use std::fs::{self, File, OpenOptions};
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use tracing::debug;

pub const MAPPED_DIR_PREFIX: &str = ".mlx-qwen4-mapped-v3-";
pub const RETIRED_CHUNK_PREFIX: &str = ".mlx-qwen4-packed-v2-";
pub const MAPPED_LOCK: &str = "lock";
pub const RETIRED_CHUNK_LOCK: &str = "budget";
// Old chunk readers did not always flock. The grace also covers a loader
// between directory creation and its first lock.
const RETIRED_SWEEP_MIN_AGE: Duration = Duration::from_secs(3600);

#[derive(Clone, Copy)]
enum RetiredPack {
    Mapped,
    Chunks,
}

impl RetiredPack {
    fn lock(self) -> &'static str {
        match self {
            Self::Mapped => MAPPED_LOCK,
            Self::Chunks => RETIRED_CHUNK_LOCK,
        }
    }

    fn reason(self) -> &'static str {
        match self {
            Self::Mapped => "retired mapped pack",
            Self::Chunks => "retired chunk pack",
        }
    }
}

fn has_identity_suffix(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix).is_some_and(|suffix| {
        suffix.len() == 64
            && suffix
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    })
}

fn retired_pack(dir: &Path) -> Option<RetiredPack> {
    let name = dir.file_name()?.to_str()?;
    if has_identity_suffix(name, MAPPED_DIR_PREFIX) {
        Some(RetiredPack::Mapped)
    } else if has_identity_suffix(name, RETIRED_CHUNK_PREFIX) {
        Some(RetiredPack::Chunks)
    } else {
        None
    }
}

fn is_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| meta.is_dir())
}

fn newest_mtime(dir: &Path) -> Option<SystemTime> {
    let mut newest = fs::symlink_metadata(dir).ok()?.modified().ok()?;
    for entry in fs::read_dir(dir).ok()?.flatten() {
        newest = newest.max(fs::symlink_metadata(entry.path()).ok()?.modified().ok()?);
    }
    Some(newest)
}

fn idle(dir: &Path) -> bool {
    SystemTime::now()
        .checked_sub(RETIRED_SWEEP_MIN_AGE)
        .is_some_and(|cutoff| newest_mtime(dir).is_some_and(|mtime| mtime < cutoff))
}

/// Return the open lock file, or `None` inside `Some` when the legacy writer
/// had not created its lock yet. Any live holder or metadata error keeps the
/// directory. The inode check refuses a lock replaced during acquisition.
fn try_exclusive_lock(path: &Path) -> Option<Option<File>> {
    let file = match OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .or_else(|_| File::open(path))
    {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Some(None),
        Err(_) => return None,
    };
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return None;
    }
    let held = file.metadata().ok()?;
    let live = fs::metadata(path).ok()?;
    (held.dev() == live.dev() && held.ino() == live.ino()).then_some(Some(file))
}

fn remove_retired(dir: &Path, kind: RetiredPack) {
    let Ok(before) = fs::symlink_metadata(dir) else {
        return;
    };
    if !before.is_dir() {
        return;
    }
    let Some(_guard) = try_exclusive_lock(&dir.join(kind.lock())) else {
        debug!(
            "qwen4 cache: keeping {} (legacy lock is held)",
            dir.display()
        );
        return;
    };
    // Recheck the name, inode, and grace with the lock held. A newly created
    // or replaced directory is not the one whose idleness was observed.
    let still_retired = fs::symlink_metadata(dir).is_ok_and(|now| {
        now.is_dir()
            && now.dev() == before.dev()
            && now.ino() == before.ino()
            && retired_pack(dir).is_some()
            && idle(dir)
    });
    if !still_retired {
        return;
    }
    match fs::remove_dir_all(dir) {
        Ok(()) => debug!("qwen4 cache: removed {} ({})", dir.display(), kind.reason()),
        Err(error) => debug!("qwen4 cache: failed to remove {}: {error}", dir.display()),
    }
}

/// Remove the two retired on-disk weight formats after one release of direct
/// residency. No root or marker is created. Symlinks, files, foreign suffixes,
/// fresh directories, and locked legacy readers are left untouched.
pub fn sweep_old_packs(root: &Path) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Ok(entries) = fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if !is_real_dir(&dir) || !idle(&dir) {
                continue;
            }
            if let Some(kind) = retired_pack(&dir) {
                remove_retired(&dir, kind);
            }
        }
    }));
}

pub(super) fn cache_root(source: &Path) -> PathBuf {
    std::env::var_os("HOME").map_or_else(
        || source.parent().unwrap_or(Path::new(".")).to_path_buf(),
        |home| {
            PathBuf::from(home).join(if cfg!(target_os = "macos") {
                "Library/Caches/mlx-node/qwen4-packed"
            } else {
                ".cache/mlx-node/qwen4-packed"
            })
        },
    )
}
