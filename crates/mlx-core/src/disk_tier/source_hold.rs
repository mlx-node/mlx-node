//! The open of a tier that moves another namespace's objects into its own:
//! the source namespace is held from the open on, so no start's quota
//! measure or 14-day rule removes it while its objects move.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use super::{
    CacheDisk, DiskTier, DiskTierOptions, PersistentIdentity, Taken, idle_caches, is_plain_dir,
    named, namespace_name, open_tier, owned_by_me, remove_locked_dir, remove_stale, take_lock,
    usage,
};

/// Another namespace of the cache root whose objects this load moves into
/// its own, with its lock taken.
pub(crate) struct SourceHold {
    pub dir: PathBuf,
    pub identity: PersistentIdentity,
    /// Its objects' bytes when the hold was taken.
    pub bytes: u64,
    _lock: File,
}

impl DiskTier {
    /// `read` of the held source namespace; `None` when this tier holds none.
    pub(crate) fn with_source<R>(&self, read: impl FnOnce(&SourceHold) -> R) -> Option<R> {
        self.source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(read)
    }

    /// Removes the held source namespace under its lock, then lets the lock
    /// go. False when this tier holds none, the lock no longer names the
    /// directory, or the directory could not go; the hold ends either way.
    pub(crate) fn remove_source(&self) -> bool {
        let Some(hold) = self
            .source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            return false;
        };
        named(&hold.dir, &hold._lock) && remove_locked_dir(&hold.dir, Some(hold._lock))
    }
}

/// [`super::open_disk_tier`] for a load that moves the objects of the
/// namespace `source` names into its own: once its own persistent tier is
/// open, and before any cache of the root is measured or aged out, the
/// source's lock is taken and kept in the tier ([`DiskTier::with_source`])
/// and its time set to now, so neither this start nor any other removes it.
/// `source` runs only for a persistent tier; a source nobody made, or one
/// another process holds, is not held.
pub(crate) fn open_disk_tier_with_source(
    options: &DiskTierOptions,
    identity: impl FnOnce() -> Option<PersistentIdentity>,
    source: impl FnOnce() -> Option<PersistentIdentity>,
    state_bytes: u64,
) -> Option<Arc<DiskTier>> {
    let root = options.cache_root();
    let mut caches = root.as_deref().map_or_else(Vec::new, idle_caches);
    let tier = (options.cache_disk != CacheDisk::Off)
        .then(|| open_tier(options, identity, state_bytes, &caches, None))
        .flatten();
    if let (Some(tier), Some(root)) = (tier.as_ref().filter(|tier| tier.persistent), root)
        && let Some(source) = source()
    {
        let dir = root.join(&source.namespace);
        let own = source.namespace == tier.namespace;
        let held = hold_source(&root, source, &tier.namespace);
        // A source another process locked after the scan is not idle
        // either; one with no lock stays in the list and ages out.
        if !own && !matches!(held, Held::Not) {
            caches.retain(|cache| cache.path != dir);
        }
        if let Held::Mine(hold) = held {
            *tier
                .source
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(hold);
        }
    }
    let mut others = remove_stale(caches);
    if let Some(tier) = tier.as_ref().filter(|tier| tier.persistent) {
        others.retain(|cache| cache.path != tier.manager.root());
        others.sort_by_key(|cache| cache.last_use);
        *tier
            .others
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = others.into();
        tier.measure();
    }
    tier
}

enum Held {
    Mine(SourceHold),
    /// Someone else holds its lock.
    Other,
    Not,
}

/// The source namespace `identity` names under `root`, its lock taken and
/// its time set to now; `Not` when it is this tier's own, is no directory
/// of this user, or has no lock.
fn hold_source(root: &Path, identity: PersistentIdentity, own: &str) -> Held {
    if identity.namespace == own || !namespace_name(&identity.namespace) {
        return Held::Not;
    }
    let dir = root.join(&identity.namespace);
    let Ok(meta) = fs::symlink_metadata(&dir) else {
        return Held::Not;
    };
    if !is_plain_dir(&meta) || !owned_by_me(&dir, &meta) {
        return Held::Not;
    }
    let lock = match take_lock(&dir) {
        Taken::Lock(lock) => lock,
        Taken::Held => return Held::Other,
        Taken::NoLock => return Held::Not,
    };
    let _ = lock.set_modified(SystemTime::now());
    let (bytes, _) = usage(&dir);
    Held::Mine(SourceHold {
        dir,
        identity,
        bytes,
        _lock: lock,
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod remove_source_tests {
    use super::*;
    use crate::disk_tier::{GIB, LOCK_FILE, VOLUMES, Volume};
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
        let tier = open_disk_tier_with_source(&opts, || id(own), || id(src), 160)
            .expect("persistent tier");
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
}
