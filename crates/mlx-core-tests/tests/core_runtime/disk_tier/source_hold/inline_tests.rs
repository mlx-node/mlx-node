use std::fs::{self, File};
use std::path::PathBuf;

use mlx_core::disk_tier::source_hold::open_disk_tier_with_source;
use mlx_core::disk_tier::{
    CacheDisk, DiskTierOptions, GIB, LOCK_FILE, PersistentIdentity, VOLUMES, Volume,
};
use mlx_paged_attn::ColdCacheFingerprint;

#[test]
fn remove_source_removes_held_directory_and_ends_hold() {
    let root_path =
        std::env::temp_dir().join(format!("mlx-source-hold-remove-{}", uuid::Uuid::new_v4()));
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            VOLUMES.with(|volumes| volumes.borrow_mut().clear());
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root_path.clone());
    let tmp = root_path.join("tmp");
    let cache = root_path.join("cache");
    fs::create_dir_all(&tmp).unwrap();
    fs::create_dir_all(&cache).unwrap();
    VOLUMES.with(|volumes| {
        volumes.borrow_mut().push((
            root_path.clone(),
            Some(Volume {
                available: 2048 * GIB,
                size: 4096 * GIB,
                local: true,
                mount: "/Volumes/Test".to_string(),
            }),
        ));
    });

    let own = "0123456789abcdef0123456789abcdef";
    let src = "55555555555555555555555555555555";
    let src_dir = cache.join(src);
    fs::create_dir_all(&src_dir).unwrap();
    File::create(src_dir.join(LOCK_FILE)).unwrap();
    fs::write(src_dir.join("object.safetensors"), vec![9u8; 4096]).unwrap();

    let id = |ns: &str| {
        let fp = ColdCacheFingerprint::from_components([ns.as_bytes()]);
        Some(PersistentIdentity {
            namespace: ns.to_string(),
            state: fp,
            kv: fp,
        })
    };
    let opts = DiskTierOptions {
        cache_disk: CacheDisk::Bytes(1 << 24),
        persistent: true,
        cache_dir: Some(cache),
        temp_root: Some(tmp),
    };
    let tier =
        open_disk_tier_with_source(&opts, || id(own), || id(src), 160).expect("persistent tier");
    assert!(tier.with_source(|hold| hold.bytes == 4096) == Some(true));
    assert!(
        tier.remove_source(),
        "remove_source must remove the held source directory"
    );
    assert!(
        !src_dir.exists(),
        "source directory must be removed from disk"
    );
    assert!(tier.with_source(|_| ()).is_none());
    assert!(
        !tier.remove_source(),
        "a second remove_source after the hold ended must return false"
    );
}
