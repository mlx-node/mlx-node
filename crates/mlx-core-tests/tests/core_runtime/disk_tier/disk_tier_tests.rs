mod mode_tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use mlx_core::disk_tier::{
        CacheDisk, DiskTierOptions, GIB, PersistentIdentity, TEST_WRITER, TierHandle, VOLUMES,
        Volume, open_disk_tier, writer_shape,
    };
    use mlx_paged_attn::{ColdCacheFingerprint, DEFAULT_QUEUE_DEPTH};

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("mlx-disk-tier-mode-{tag}-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            VOLUMES.with(|volumes| volumes.borrow_mut().clear());
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn tier_handle_mode_tracks_default_open_close_and_drop() {
        assert_eq!(TierHandle::default().mode(), "off");
        assert_eq!(TierHandle::of(None).mode(), "off");

        let root = TempRoot::new("lifecycle");
        let tmp = root.join("tmp");
        let cache = root.join("cache");
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(&cache).unwrap();
        VOLUMES.with(|volumes| {
            volumes.borrow_mut().push((
                root.0.clone(),
                Some(Volume {
                    available: 200 * GIB,
                    size: 512 * GIB,
                    local: true,
                    mount: "/Volumes/Test".to_string(),
                }),
            ));
        });

        // Open temp -> "temp", then close -> "off".
        let temp_opts = DiskTierOptions {
            temp_root: Some(tmp.clone()),
            ..DiskTierOptions::default()
        };
        let temp_tier =
            open_disk_tier(&temp_opts, || None, 1024).expect("open temporary disk tier");
        let temp_handle = TierHandle::of(Some(&temp_tier));
        assert_eq!(temp_handle.mode(), "temp");
        assert!(temp_tier.close(Instant::now() + Duration::from_secs(2)));
        assert_eq!(temp_handle.mode(), "off");
        drop(temp_tier);
        assert_eq!(temp_handle.mode(), "off");

        // Open persistent -> "persistent", then close -> "off".
        let ns = "0123456789abcdef0123456789abcdef";
        let fp = ColdCacheFingerprint::from_components([ns.as_bytes()]);
        let persist_opts = DiskTierOptions {
            cache_disk: CacheDisk::Auto,
            persistent: true,
            cache_dir: Some(cache.clone()),
            temp_root: Some(tmp.clone()),
        };
        let persist_tier = open_disk_tier(
            &persist_opts,
            || {
                Some(PersistentIdentity {
                    namespace: ns.to_string(),
                    state: fp,
                    kv: fp,
                })
            },
            1024,
        )
        .expect("open persistent disk tier");
        let persist_handle = TierHandle::of(Some(&persist_tier));
        assert_eq!(persist_handle.mode(), "persistent");
        assert!(persist_tier.close(Instant::now() + Duration::from_secs(2)));
        assert_eq!(persist_handle.mode(), "off");
        drop(persist_tier);

        // Open temp then drop without explicit close -> weak upgrade fails -> "off".
        let drop_tier =
            open_disk_tier(&temp_opts, || None, 1024).expect("open temporary disk tier for drop");
        let drop_handle = TierHandle::of(Some(&drop_tier));
        assert_eq!(drop_handle.mode(), "temp");
        drop(drop_tier);
        assert_eq!(drop_handle.mode(), "off");
    }

    #[test]
    fn writer_shape_honors_default_and_override_queue_depth() {
        let prev = TEST_WRITER.with(|cell| cell.replace(None));
        let default_shape = writer_shape(None, 4096);
        let custom_shape = writer_shape(Some(64), 4096);
        let clamped_shape = writer_shape(Some(0), 4096);
        TEST_WRITER.with(|cell| cell.set(prev));
        assert_eq!(DEFAULT_QUEUE_DEPTH, 8);
        assert_eq!(default_shape, (32, 4096));
        assert_eq!(custom_shape, (64, 4096));
        assert_eq!(clamped_shape, (1, 4096));
    }
}

#[cfg(windows)]
mod windows_tests {
    use std::sync::mpsc;

    use mlx_paged_attn::{
        ColdCacheKey, ColdGroup, ColdStateLabel, ColdStateLayout, ColdStateObject, EnqueueRefused,
        Landed, MakeRoom,
    };

    use std::fs::{self, File, OpenOptions};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, Instant, SystemTime};

    use mlx_core::disk_tier::{
        CacheDisk, DiskTier, DiskTierOptions, GIB, Idle, LOCK_FILE, PersistentIdentity,
        PersistentOpen, TEMP_PREFIX, Taken, VOLUMES, Volume, automatic_disk_refusal, idle_caches,
        is_win_transient_open_or_rename_error, mark_posix_delete_on_close, named, open_disk_tier,
        open_or_create_lock, open_persistent_dir_with_wait, owned_by_me, remove_idle,
        remove_locked_dir, sweep_temp_leftovers, take_lock, take_or_create_lock, try_lock,
        volume_of,
    };
    use mlx_paged_attn::ColdCacheFingerprint;

    const NS: &str = "0123456789abcdef0123456789abcdef";
    const NS_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const NS_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    struct WinRoot(PathBuf);

    impl WinRoot {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("mlx-disk-tier-win-{tag}-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for WinRoot {
        fn drop(&mut self) {
            VOLUMES.with(|volumes| volumes.borrow_mut().clear());
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn test_volume(size_gib: u64, available_gib: u64) -> Volume {
        Volume {
            available: available_gib * GIB,
            size: size_gib * GIB,
            local: true,
            mount: r"C:\".to_string(),
        }
    }

    fn set_volume(root: &Path, volume: Option<Volume>) {
        VOLUMES.with(|volumes| volumes.borrow_mut().push((root.to_path_buf(), volume)));
    }

    fn identity(namespace: &str) -> Option<PersistentIdentity> {
        let fp = ColdCacheFingerprint::from_components([namespace.as_bytes()]);
        Some(PersistentIdentity {
            namespace: namespace.to_string(),
            state: fp,
            kv: fp,
        })
    }

    fn plant_namespace(cache: &Path, name: &str, bytes: u64, age: Duration) -> PathBuf {
        let dir = cache.join(name);
        fs::create_dir_all(&dir).unwrap();
        let when = SystemTime::now() - age;
        for file in [LOCK_FILE, "object.safetensors"] {
            let handle = File::create(dir.join(file)).unwrap();
            if file != LOCK_FILE {
                handle.set_len(bytes).unwrap();
            }
            handle.set_modified(when).unwrap();
        }
        dir
    }

    fn tiny_state(
        fingerprint: ColdCacheFingerprint,
        payload_bytes: usize,
        salt: u32,
    ) -> ColdStateObject {
        let tokens: Vec<u32> = (salt..salt + 16).collect();
        let key = ColdCacheKey::chain(
            ColdGroup::DFlash2State,
            fingerprint,
            None,
            &tokens,
            &[],
            0,
            0,
        );
        ColdStateObject {
            key,
            fingerprint,
            layout: ColdStateLayout {
                boundary_tokens: 16,
                spans: vec![payload_bytes as u64 - 64, 64],
                geometry: "gdn 1 3 14 2 4 3\n".to_string(),
            },
            label: ColdStateLabel {
                tokens,
                extra_keys: Vec::new(),
                salt: 0,
                last_used: 1,
                checkpoint: false,
            },
            payload: vec![7u8; payload_bytes],
        }
    }

    fn release(tier: Arc<DiskTier>) {
        let dir = tier.persistent.then(|| tier.dir());
        drop(tier);
        let Some(dir) = dir else { return };
        let deadline = Instant::now() + Duration::from_secs(10);
        while matches!(take_lock(&dir), Taken::Held) {
            assert!(
                Instant::now() < deadline,
                "closed persistent tier's writer must release its lock"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn windows_measure_volume_returns_local_fixed_volume() {
        let temp = std::env::temp_dir();
        let vol = volume_of(&temp).expect("temp_dir must sit on a measurable Windows volume");
        assert!(vol.size > 0);
        assert!(vol.available <= vol.size);
        assert!(vol.local, "local temp volume must be reported local");
        assert!(!vol.mount.is_empty());

        // Non-local volume is rejected by `automatic_disk_refusal`.
        let remote = Volume {
            local: false,
            mount: r"\\server\share\".to_string(),
            ..vol
        };
        assert_eq!(
            automatic_disk_refusal(Some(&remote), 0, GIB).as_deref(),
            Some(r"\\server\share\ is not a local volume")
        );
    }

    #[test]
    fn windows_temp_tier_open_write_close_and_sweep() {
        let root = WinRoot::new("temp");
        let tmp = root.join("tmp");
        fs::create_dir_all(&tmp).unwrap();
        set_volume(&root.0, Some(test_volume(1024, 200)));

        let options = DiskTierOptions {
            temp_root: Some(tmp.clone()),
            ..DiskTierOptions::default()
        };
        let tier = open_disk_tier(&options, || None, 160).expect("temporary tier");
        assert!(!tier.persistent);
        assert!(tier.is_open());
        assert_eq!(tier.open_namespace(), None);
        let dir = tier.dir();
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with(TEMP_PREFIX), "{name}");
        assert!(matches!(take_lock(&dir), Taken::Held));
        let names: Vec<String> = fs::read_dir(&tmp)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec![name], "no dot-prefixed staging dir may remain");

        let (tx, rx) = mpsc::channel();
        let object = tiny_state(tier.state_fingerprint, 160, 0);
        let key = object.key;
        tier.manager
            .enqueue_state(object, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Landed::State { ok: true, .. }
        ));
        assert!(tier.manager.contains_in(&key, ColdGroup::DFlash2State));

        assert!(tier.while_held(|| 42) == Some(42));
        let held = Arc::clone(&tier);
        assert!(held.close(Instant::now() + Duration::from_secs(5)));
        assert!(!tier.is_open());
        assert_eq!(tier.while_held(|| 42), None);
        assert!(
            !dir.exists(),
            "closing a temporary tier on Windows must remove its directory"
        );
        let refused = tier.manager.enqueue_state(
            tiny_state(tier.state_fingerprint, 160, 1),
            MakeRoom::Evict,
            tx,
        );
        assert!(matches!(refused, Err(EnqueueRefused::Gone(_))));
        drop(held);
        drop(tier);

        // Sweep removes crashed dirs while sparing live locked and dot-creating dirs.
        let plant = |dir_name: &str| {
            let d = tmp.join(dir_name);
            fs::create_dir_all(&d).unwrap();
            File::create(d.join(LOCK_FILE)).unwrap();
            fs::write(d.join("payload.bin"), b"stale").unwrap();
            d
        };
        let crashed = plant("mlx-node-cache-crashed");
        let live = plant("mlx-node-cache-live");
        let Taken::Lock(live_lock) = take_lock(&live) else {
            panic!("must acquire lock on live dir");
        };
        let creating = plant(".mlx-node-cache-new-staging");

        assert_eq!(sweep_temp_leftovers(&tmp), 1);
        assert!(!crashed.exists(), "unlocked temp leftover must be swept");
        assert!(live.exists(), "locked temp dir must be spared");
        assert!(creating.exists(), "dot-prefixed staging dir must be spared");
        drop(live_lock);
    }

    #[test]
    fn windows_persistent_namespace_locking_stale_and_quota_eviction() {
        let root = WinRoot::new("persistent");
        let tmp = root.join("tmp");
        let cache = root.join("cache");
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(&cache).unwrap();
        set_volume(&root.0, Some(test_volume(4096, 2048)));

        let options = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(1 << 20),
            persistent: true,
            cache_dir: Some(cache.clone()),
            temp_root: Some(tmp.clone()),
        };

        // First open takes the persistent namespace; second falls back to temp.
        let first = open_disk_tier(&options, || identity(NS), 160).expect("persistent tier");
        assert!(first.persistent);
        assert_eq!(first.open_namespace().as_deref(), Some(NS));
        assert_eq!(first.dir(), cache.join(NS));
        let second = open_disk_tier(&options, || identity(NS), 160).expect("fallback tier");
        assert!(
            !second.persistent,
            "held namespace must fall back to temporary tier"
        );
        assert_ne!(second.dir(), first.dir());
        drop(second);
        release(first);

        // Stale (>14d) namespace is swept on open; fresh sibling stays.
        let day = Duration::from_secs(24 * 60 * 60);
        let stale = plant_namespace(&cache, NS_A, 200 << 10, 15 * day);
        let fresh = plant_namespace(&cache, NS_B, 100 << 10, day);
        let tier = open_disk_tier(&options, || identity(NS), 160).expect("persistent tier");
        assert!(tier.persistent);
        assert!(!stale.exists(), "14-day stale namespace must be removed");
        assert!(fresh.exists());
        release(tier);

        // Growing tier evicts oldest unlocked idle sibling while sparing locked sibling.
        let older = plant_namespace(&cache, NS_A, 600 << 10, 2 * day);
        let tier = open_disk_tier(&options, || identity(NS), 160).expect("persistent tier");
        assert!(older.exists() && fresh.exists());

        let (tx, rx) = mpsc::channel();
        tier.manager
            .enqueue_state(
                tiny_state(tier.state_fingerprint, 600 << 10, 0),
                MakeRoom::Evict,
                tx.clone(),
            )
            .unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Landed::State { ok: true, .. }
        ));
        tier.measure();
        assert!(
            !older.exists(),
            "oldest unlocked idle sibling must be evicted"
        );
        assert!(fresh.exists());

        let Taken::Lock(held_sibling) = take_lock(&fresh) else {
            panic!("lock fresh sibling");
        };
        tier.manager
            .enqueue_state(
                tiny_state(tier.state_fingerprint, 340 << 10, 100),
                MakeRoom::Evict,
                tx,
            )
            .unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Landed::State { ok: true, .. }
        ));
        tier.measure();
        assert!(fresh.exists(), "locked sibling must be spared by measure");
        drop(held_sibling);
        release(tier);
    }

    #[test]
    fn windows_named_detects_missing_and_replaced_lock() {
        let root = WinRoot::new("named");
        let dir = root.join(NS);
        fs::create_dir_all(&dir).unwrap();
        let held = open_or_create_lock(&dir).unwrap();
        assert!(named(&dir, &held));

        // Unlink `lock` via POSIX disposition while `held` remains open.
        let deleter = open_or_create_lock(&dir).unwrap();
        assert!(mark_posix_delete_on_close(&deleter));
        drop(deleter);
        assert!(!named(&dir, &held), "unlinked lock must no longer match");

        // Creating a fresh `lock` allocates a distinct NTFS file index.
        let replacement = open_or_create_lock(&dir).unwrap();
        assert!(
            !named(&dir, &held),
            "replaced lock at same path must not match stale handle"
        );
        assert!(named(&dir, &replacement));
        drop(replacement);
        drop(held);
    }

    #[test]
    fn windows_owned_by_me_accepts_current_user_dir_and_rejects_other_or_missing() {
        let root = WinRoot::new("owned");
        let meta = fs::symlink_metadata(&root.0).unwrap();
        assert!(
            owned_by_me(&root.0, &meta),
            "current user's temp directory must pass owned_by_me"
        );

        let file_path = root.join("regular.txt");
        fs::write(&file_path, b"payload").unwrap();
        let file_meta = fs::symlink_metadata(&file_path).unwrap();
        assert!(
            !owned_by_me(&file_path, &file_meta),
            "regular file must fail owned_by_me"
        );

        // Missing path must fail closed even when passed valid directory metadata.
        assert!(
            !owned_by_me(&root.join("does-not-exist"), &meta),
            "missing path must fail closed"
        );

        // `C:\Windows` is owned by `NT SERVICE\TrustedInstaller` on standard
        // Windows installs, never by a normal/admin user account.
        let win_dir = Path::new(r"C:\Windows");
        if let Ok(win_meta) = fs::symlink_metadata(win_dir) {
            assert!(
                !owned_by_me(win_dir, &win_meta),
                "C:\\Windows must not be reported as owned by the current user"
            );
        }
    }

    #[test]
    fn windows_disk_tier_dirs_have_private_protected_dacl_and_preserve_parent() {
        use mlx_paged_attn::win_security::{current_user_sid_string, inspect_object_security};
        use std::collections::BTreeSet;

        let root = WinRoot::new("private-dacl");
        let tmp = root.join("tmp");
        let cache = root.join("cache");
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(&cache).unwrap();
        let tmp_before = inspect_object_security(&tmp).expect("inspect tmp parent before");
        let cache_before = inspect_object_security(&cache).expect("inspect cache parent before");
        set_volume(&root.0, Some(test_volume(4096, 2048)));

        let user_sid = current_user_sid_string().expect("current user SID");
        let mut expected_sids = BTreeSet::new();
        expected_sids.insert("S-1-5-18".to_string());
        expected_sids.insert("S-1-5-32-544".to_string());
        expected_sids.insert(user_sid.clone());

        // 1. Temporary tier directory has protected private DACL + Owner == TokenUser,
        //    and leaves existing `temp_root`'s ACL untouched.
        let temp_opts = DiskTierOptions {
            temp_root: Some(tmp.clone()),
            ..DiskTierOptions::default()
        };
        let temp_tier = open_disk_tier(&temp_opts, || None, 160).expect("temp tier");
        let temp_summary = inspect_object_security(&temp_tier.dir()).expect("inspect temp dir");
        assert_eq!(temp_summary.owner_sid, user_sid);
        assert!(
            temp_summary.dacl_protected,
            "temp tier dir must have SE_DACL_PROTECTED"
        );
        let temp_aces: BTreeSet<String> = temp_summary.ace_sids.into_iter().collect();
        assert_eq!(temp_aces, expected_sids);
        assert_eq!(
            inspect_object_security(&tmp).expect("inspect tmp parent after"),
            tmp_before,
            "temp_root's existing ACL must not be modified"
        );
        assert!(temp_tier.close(Instant::now() + Duration::from_secs(5)));
        drop(temp_tier);

        // 2. Persistent namespace directory has protected private DACL + Owner == TokenUser,
        //    and leaves existing `--cache-dir` parent's ACL untouched.
        let persist_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(1 << 20),
            persistent: true,
            cache_dir: Some(cache.clone()),
            temp_root: Some(tmp),
        };
        let persist_tier =
            open_disk_tier(&persist_opts, || identity(NS), 160).expect("persistent tier");
        assert!(persist_tier.persistent);
        let ns_dir = persist_tier.dir();
        let ns_summary = inspect_object_security(&ns_dir).expect("inspect namespace dir");
        assert_eq!(ns_summary.owner_sid, user_sid);
        assert!(
            ns_summary.dacl_protected,
            "persistent namespace dir must have SE_DACL_PROTECTED"
        );
        let ns_aces: BTreeSet<String> = ns_summary.ace_sids.into_iter().collect();
        assert_eq!(ns_aces, expected_sids);
        assert_eq!(
            inspect_object_security(&cache).expect("inspect cache parent after"),
            cache_before,
            "existing --cache-dir parent's ACL must not be modified"
        );
        release(persist_tier);
    }

    #[test]
    fn windows_remove_idle_acquires_lock_and_protects_paused_or_active_opener() {
        let root = WinRoot::new("evict-race");
        let cache = root.join("cache");
        fs::create_dir_all(&cache).unwrap();

        // Unlocked removal must always fail closed.
        let guard_dir = cache.join(NS);
        fs::create_dir(&guard_dir).unwrap();
        assert!(
            !remove_locked_dir(&guard_dir, None),
            "remove_locked_dir without a held lock must fail closed"
        );
        assert!(guard_dir.is_dir());

        // Case A: opener pauses after `create_dir(&dir)` with no `lock` yet;
        // `idle_caches` snapshots the lock-less directory, then opener resumes,
        // acquires its lock, and writes a payload before `remove_idle` runs.
        // `remove_idle` must acquire an exclusive lock first and refuse to touch
        // the now-active namespace until the opener releases it.
        let snapshot = idle_caches(&cache);
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot[0].path, guard_dir);

        let opener_lock = open_or_create_lock(&guard_dir).unwrap();
        assert!(try_lock(&opener_lock));
        assert!(named(&guard_dir, &opener_lock));
        let payload = guard_dir.join("object.safetensors");
        fs::write(&payload, b"active-payload").unwrap();

        assert!(
            !remove_idle(&snapshot[0]),
            "remove_idle must not evict a namespace whose opener acquired the lock"
        );
        assert!(named(&guard_dir, &opener_lock));
        assert_eq!(fs::read(&payload).unwrap(), b"active-payload");

        drop(opener_lock);
        assert!(
            remove_idle(&snapshot[0]),
            "remove_idle must evict once the opener releases its lock"
        );
        assert!(!guard_dir.exists());

        // Case B: opener pauses after `create_dir(&dir)` with no `lock` yet, and
        // `remove_idle` beats it to the directory. `remove_idle` acquires its own
        // exclusive lock via `take_or_create_lock` and removes the empty directory;
        // the paused opener fails `open_or_create_lock` with NotFound and then
        // `open_persistent_dir_with_wait` cleanly republishes a locked namespace
        // with no leftover `.mlx-node-ns-new-*` staging directory.
        fs::create_dir(&guard_dir).unwrap();
        let idle = Idle {
            path: guard_dir.clone(),
            bytes: 0,
            last_use: SystemTime::UNIX_EPOCH,
        };
        assert!(remove_idle(&idle));
        assert!(!guard_dir.exists());
        assert_eq!(
            open_or_create_lock(&guard_dir).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );

        let PersistentOpen::Open { dir, lock } =
            open_persistent_dir_with_wait(&cache, NS, Duration::from_secs(2))
        else {
            panic!("open_persistent_dir_with_wait must publish a fresh namespace");
        };
        assert_eq!(dir, guard_dir);
        assert!(dir.join(LOCK_FILE).is_file());
        assert!(named(&dir, &lock));
        let entries: Vec<String> = fs::read_dir(&cache)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries,
            vec![NS.to_string()],
            "no staging directory may remain after publish"
        );
        assert!(
            !remove_idle(&idle),
            "published namespace must be protected while its lock is held"
        );
        drop(lock);
        assert!(remove_idle(&idle));
        assert!(!dir.exists());

        // Case C: an abandoned lock-less namespace with payload stays eligible
        // for `idle_caches` and is safely evicted under lock by `remove_idle`.
        let lockless = cache.join(NS_A);
        fs::create_dir(&lockless).unwrap();
        fs::write(lockless.join("object.safetensors"), b"stale").unwrap();
        let listed = idle_caches(&cache);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].path, lockless);
        assert!(remove_idle(&listed[0]));
        assert!(!lockless.exists());
    }

    #[test]
    fn windows_concurrent_open_persistent_dir_vs_remove_idle_preserves_active_payload() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let root = WinRoot::new("concurrent-evict");
        let cache = root.join("cache");
        fs::create_dir_all(&cache).unwrap();
        let ns_dir = cache.join(NS);

        let stop = Arc::new(AtomicBool::new(false));
        let evict_attempts = Arc::new(AtomicUsize::new(0));
        let evict_successes = Arc::new(AtomicUsize::new(0));

        let evictor = {
            let cache = cache.clone();
            let ns_dir = ns_dir.clone();
            let stop = Arc::clone(&stop);
            let evict_attempts = Arc::clone(&evict_attempts);
            let evict_successes = Arc::clone(&evict_successes);
            std::thread::spawn(move || {
                let target = Idle {
                    path: ns_dir,
                    bytes: 0,
                    last_use: SystemTime::UNIX_EPOCH,
                };
                while !stop.load(Ordering::Relaxed) {
                    let _ = idle_caches(&cache);
                    evict_attempts.fetch_add(1, Ordering::Relaxed);
                    if remove_idle(&target) {
                        evict_successes.fetch_add(1, Ordering::Relaxed);
                    }
                    std::thread::yield_now();
                }
            })
        };

        for iter in 0..40usize {
            let (dir, lock) =
                match open_persistent_dir_with_wait(&cache, NS, Duration::from_secs(5)) {
                    PersistentOpen::Open { dir, lock } => (dir, lock),
                    PersistentOpen::Held(dir) => {
                        panic!(
                            "iter {iter}: unexpected Held waiting for evictor on {}",
                            dir.display()
                        )
                    }
                    PersistentOpen::Failed(error) => {
                        panic!("iter {iter}: open_persistent_dir_with_wait failed: {error}")
                    }
                };
            assert!(named(&dir, &lock), "iter {iter}: lock must name directory");

            let payload_path = dir.join("object.safetensors");
            let payload = format!("active-iteration-{iter}");
            fs::write(&payload_path, &payload).unwrap();

            // Give the evictor thread time to hammer `remove_idle` while our lock is held.
            std::thread::sleep(Duration::from_millis(2));
            assert!(
                named(&dir, &lock),
                "iter {iter}: evictor must not unlink an active namespace's lock"
            );
            assert_eq!(
                fs::read_to_string(&payload_path).unwrap(),
                payload,
                "iter {iter}: evictor must not delete or corrupt an active payload"
            );

            drop(lock);
            // Pause briefly on alternating iterations so the evictor actively
            // removes the unlocked namespace and forces republish + retry races.
            if iter & 1 == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while evict_successes.load(Ordering::Relaxed) == 0 && Instant::now() < wait_deadline {
            std::thread::sleep(Duration::from_millis(5));
        }

        stop.store(true, Ordering::Relaxed);
        evictor.join().unwrap();
        assert!(
            evict_attempts.load(Ordering::Relaxed) > 0,
            "evictor thread must have executed concurrent eviction attempts"
        );
        assert!(
            evict_successes.load(Ordering::Relaxed) > 0,
            "evictor thread must have evicted the unlocked namespace between opens"
        );
    }

    #[test]
    fn windows_remove_locked_dir_preserves_lock_when_entry_removal_fails() {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};

        // Transient open/rename error classification covers PermissionDenied and
        // ERROR_SHARING_VIOLATION (32) without matching unrelated errors.
        assert!(is_win_transient_open_or_rename_error(
            &std::io::Error::from(std::io::ErrorKind::PermissionDenied)
        ));
        assert!(is_win_transient_open_or_rename_error(
            &std::io::Error::from_raw_os_error(ERROR_SHARING_VIOLATION as i32)
        ));
        assert!(!is_win_transient_open_or_rename_error(
            &std::io::Error::from(std::io::ErrorKind::NotFound)
        ));

        let root = WinRoot::new("preserve-lock");
        let dir = root.join(NS);
        fs::create_dir_all(&dir).unwrap();
        let lock = open_or_create_lock(&dir).unwrap();
        assert!(try_lock(&lock));
        assert!(named(&dir, &lock));

        // Hold an entry open without `FILE_SHARE_DELETE` so `fs::remove_file`
        // deterministically fails with `ERROR_SHARING_VIOLATION`.
        let busy_path = dir.join("busy.safetensors");
        let busy_handle = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&busy_path)
            .unwrap();
        let other_path = dir.join("other.bin");
        fs::write(&other_path, b"removable").unwrap();

        assert!(
            !remove_locked_dir(&dir, Some(lock)),
            "remove_locked_dir must return false when a non-lock entry cannot be removed"
        );
        assert!(dir.is_dir(), "directory must remain when non-empty");
        assert!(
            dir.join(LOCK_FILE).is_file(),
            "lock file must stay intact when non-lock entry removal fails"
        );
        assert!(busy_path.is_file(), "busy entry must remain on disk");
        assert!(
            !other_path.exists(),
            "other removable entries may be cleaned before failing"
        );
        // The namespace remains visible and lockable for subsequent retries.
        assert!(matches!(take_lock(&dir), Taken::Lock(_)));

        // Once the blocking handle closes, a subsequent retry removes the directory cleanly.
        drop(busy_handle);
        let retry_lock = take_or_create_lock(&dir).expect("retry lock must succeed");
        assert!(
            remove_locked_dir(&dir, Some(retry_lock)),
            "retry after blocking handle closes must remove the directory"
        );
        assert!(!dir.exists());
    }
}
