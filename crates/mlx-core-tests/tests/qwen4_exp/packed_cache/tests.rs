use mlx_core::models::qwen4_exp::packed_cache::*;
use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use std::time::SystemTime;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("qwen4-retired-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn age(path: &Path) {
    let old = SystemTime::now() - Duration::from_secs(7200);
    File::open(path).unwrap().set_modified(old).unwrap();
}

fn old_dir(root: &Path, prefix: &str, suffix: &str, lock: &str, aged: bool) -> PathBuf {
    let dir = root.join(format!("{prefix}{suffix}"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join(lock), b"lock").unwrap();
    fs::write(dir.join("weights"), vec![7; 32]).unwrap();
    if aged {
        age(&dir.join(lock));
        age(&dir.join("weights"));
        age(&dir);
    }
    dir
}

fn mapped(root: &Path, suffix: &str, aged: bool) -> PathBuf {
    old_dir(root, MAPPED_DIR_PREFIX, suffix, MAPPED_LOCK, aged)
}

fn chunks(root: &Path, suffix: &str, aged: bool) -> PathBuf {
    old_dir(root, RETIRED_CHUNK_PREFIX, suffix, RETIRED_CHUNK_LOCK, aged)
}

#[test]
fn retired_formats_are_removed_only_when_idle_and_exactly_named() {
    let temp = Temp::new();
    let id = "a".repeat(64);
    let old_mapped = mapped(&temp.0, &id, true);
    let old_chunks = chunks(&temp.0, &"b".repeat(64), true);
    let fresh = mapped(&temp.0, &"c".repeat(64), false);
    let foreign = [
        mapped(&temp.0, "abc", true),
        mapped(&temp.0, &"F".repeat(64), true),
        mapped(&temp.0, &format!("{}-backup", "d".repeat(64)), true),
        chunks(&temp.0, &"e".repeat(63), true),
    ];
    sweep_old_packs(&temp.0);
    assert!(!old_mapped.exists());
    assert!(!old_chunks.exists());
    assert!(fresh.exists(), "the idle grace protects new loaders");
    assert!(foreign.iter().all(|dir| dir.exists()));
}

#[cfg(unix)]
#[test]
fn symlinked_pack_and_validly_named_file_are_not_removed() {
    let temp = Temp::new();
    let outside = temp.0.join("outside");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("weights"), b"keep").unwrap();
    age(&outside.join("weights"));
    age(&outside);
    let link = temp
        .0
        .join(format!("{MAPPED_DIR_PREFIX}{}", "a".repeat(64)));
    std::os::unix::fs::symlink(&outside, &link).unwrap();
    age(&link);
    let file = temp
        .0
        .join(format!("{RETIRED_CHUNK_PREFIX}{}", "b".repeat(64)));
    fs::write(&file, b"not a directory").unwrap();
    age(&file);
    sweep_old_packs(&temp.0);
    assert!(link.symlink_metadata().unwrap().is_symlink());
    assert_eq!(fs::read(outside.join("weights")).unwrap(), b"keep");
    assert!(file.exists());
}

// BSD flock is per-process, so the contended-lock case needs a child.
#[test]
#[ignore = "helper process for legacy lock cleanup"]
fn cleanup_lock_child() {
    let path = std::env::var_os("MLX_QWEN4_CLEANUP_TEST_LOCK").unwrap();
    let acquired = std::env::var_os("MLX_QWEN4_CLEANUP_TEST_ACQUIRED").unwrap();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    assert_eq!(unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH) }, 0);
    fs::write(acquired, b"acquired").unwrap();
    std::thread::sleep(Duration::from_secs(60));
}

struct LockHolder(std::process::Child);

impl Drop for LockHolder {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn shared_lock_holder(dir: &Path) -> LockHolder {
    let acquired = dir
        .parent()
        .unwrap()
        .join(format!("{}.acquired", uuid::Uuid::new_v4()));
    let holder = LockHolder(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "packed_cache::tests::cleanup_lock_child",
                "--ignored",
            ])
            .env("MLX_QWEN4_CLEANUP_TEST_LOCK", dir.join(MAPPED_LOCK))
            .env("MLX_QWEN4_CLEANUP_TEST_ACQUIRED", &acquired)
            .spawn()
            .unwrap(),
    );
    for _ in 0..500 {
        if acquired.is_file() {
            return holder;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("child never acquired the legacy lock");
}

#[test]
fn shared_legacy_lock_blocks_removal_until_the_reader_leaves() {
    let temp = Temp::new();
    let dir = mapped(&temp.0, &"a".repeat(64), true);
    let holder = shared_lock_holder(&dir);
    sweep_old_packs(&temp.0);
    assert!(dir.exists(), "a legacy reader's shared lock was ignored");
    drop(holder);
    sweep_old_packs(&temp.0);
    assert!(!dir.exists());
}

#[test]
fn direct_fixture_load_creates_no_pack_root() {
    let temp = Temp::new();
    let root = temp.0.join("fresh-cache");
    let model = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let _store =
        mlx_core::models::qwen4_exp::weights::Store::open_fixture(&model, Some(&root)).unwrap();
    assert!(!root.exists(), "a direct load created a weight-pack root");
}
