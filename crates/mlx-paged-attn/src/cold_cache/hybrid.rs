//! Index operations a family with its own state objects needs beside the
//! block and sidecar paths: removal of one object, recency for a chain it
//! still needs, a sidecar read whose layout the caller checks, and a write
//! that waits for a queue slot and gives the object back when none freed.

use super::*;

/// A block or a sidecar for the writer.
pub enum ColdObject {
    Block(ColdCacheBlock),
    Sidecar(ColdSidecar),
}

impl ColdObject {
    fn into_job(self) -> WriteJob {
        match self {
            Self::Block(block) => WriteJob::Block(block),
            Self::Sidecar(sidecar) => WriteJob::Sidecar(Box::new(sidecar)),
        }
    }

    fn from_job(job: WriteJob) -> Option<Self> {
        match job {
            WriteJob::Block(block) => Some(Self::Block(block)),
            WriteJob::Sidecar(sidecar) => Some(Self::Sidecar(*sidecar)),
            _ => None,
        }
    }
}

/// Result of [`ColdCacheManager::verify_live_and_touch`], separating keys
/// confirmed missing from keys temporarily unverifiable due to transient OS
/// stat / I/O errors so callers never drop or unlink a live committed file on a
/// transient error.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VerifyLiveOutcome {
    /// Keys confirmed missing from the index or backing store (`NotFound` /
    /// cleared non-regular obstruction).
    pub missing: Vec<ColdCacheKey>,
    /// Keys still indexed but temporarily unverifiable due to transient stat /
    /// I/O errors, an uncleared obstruction, or a poisoned index lock.
    pub unverified: Vec<ColdCacheKey>,
}

impl VerifyLiveOutcome {
    /// `true` iff every checked key is indexed and verified backed by a live
    /// regular file on disk.
    pub fn is_live(&self) -> bool {
        self.missing.is_empty() && self.unverified.is_empty()
    }
}

impl ColdCacheManager {
    /// Removes the object `key` of `group`: true once its name is clear and
    /// the index no longer holds it.
    pub fn remove_object(&self, key: ColdCacheKey, group: ColdGroup) -> bool {
        let Ok(index) = self.shared.index.lock() else {
            return false;
        };
        let Some(entry) = index.entries.get(&key) else {
            return true;
        };
        if entry.group != group {
            return false;
        }
        drop(index);
        self.remove(&key) || !self.contains_in(&key, group)
    }

    /// Marks `keys` as used now in the index, so the eviction takes them
    /// after every object used before.
    pub fn touch(&self, keys: &[ColdCacheKey]) {
        let tick = now_tick();
        if let Ok(mut index) = self.shared.index.lock() {
            for key in keys {
                if let Some(entry) = index.entries.get_mut(key) {
                    entry.last_access = tick;
                }
            }
        }
    }

    /// Marks `key` as used now both in the index and on disk (updating its
    /// backing file's `mtime`), so a subsequent restart's `rebuild_index`
    /// preserves its LRU recency relative to objects written earlier (such as
    /// KV chain blocks persisted after a state blob).
    ///
    /// Fail-open on I/O errors: if opening the file or updating its timestamp
    /// fails, the in-memory `last_access` is still refreshed when `key` is
    /// indexed.
    pub fn touch_on_disk(&self, key: &ColdCacheKey) {
        let _hold = self.hold_keys(vec![*key]);
        let file_name = {
            let Ok(index) = self.shared.index.lock() else {
                return;
            };
            let Some(entry) = index.entries.get(key) else {
                return;
            };
            entry.file_name.clone()
        };
        let touched_at = SystemTime::now();
        if let Ok(file) = self.shared.root.open_existing(&file_name) {
            let _ = file.set_times(std::fs::FileTimes::new().set_modified(touched_at));
        }
        let touched_tick = touched_at
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        if let Ok(mut index) = self.shared.index.lock()
            && let Some(entry) = index.entries.get_mut(key)
            && entry.file_name == file_name
        {
            entry.last_access = entry.last_access.max(touched_tick);
        }
    }

    /// Atomically verifies that every `(key, group)` in `checks` is indexed
    /// AND backed by a live regular file on disk, refreshing LRU recency on
    /// all of them when the full set is intact.
    ///
    /// Returns a [`VerifyLiveOutcome`] separating confirmed-missing keys
    /// (pruning confirmed-missing stale index entries) from temporarily
    /// unverifiable keys (preserving index entries and `total_bytes` on
    /// transient stat/I/O errors). [`VerifyLiveOutcome::is_live`] means every
    /// entry was verified live and touched under a [`ColdKeyHold`] so no
    /// concurrent quota-evicting write could evict a member between checks.
    pub fn verify_live_and_touch(&self, checks: &[(ColdCacheKey, ColdGroup)]) -> VerifyLiveOutcome {
        let mut outcome = VerifyLiveOutcome::default();
        if checks.is_empty() {
            return outcome;
        }
        // Hold every key first so the writer cannot quota-evict any member
        // between index lookup, backing-file stat, and LRU touch.
        let _hold = self.hold_keys(checks.iter().map(|(key, _)| *key).collect());

        let mut to_stat: Vec<(ColdCacheKey, String)> = Vec::with_capacity(checks.len());
        {
            let Ok(mut index) = self.shared.index.lock() else {
                for &(key, _) in checks {
                    if !outcome.unverified.contains(&key) {
                        outcome.unverified.push(key);
                    }
                }
                return outcome;
            };
            for &(key, group) in checks {
                match index.entries.get(&key) {
                    Some(entry) if entry.group == group => {
                        to_stat.push((key, entry.file_name.clone()));
                    }
                    _ => {
                        if !outcome.missing.contains(&key) {
                            outcome.missing.push(key);
                        }
                    }
                }
            }
            if outcome.missing.is_empty() {
                let tick = now_tick();
                for &(key, _) in checks {
                    if let Some(entry) = index.entries.get_mut(&key) {
                        entry.last_access = tick;
                    }
                }
            }
        }

        // Check backing-file presence outside the index lock while `_hold`
        // prevents eviction. Preserve exact `io::ErrorKind` so transient OS
        // stat errors (`EACCES`, `EIO`, `EMFILE`, etc.) never de-index or drop
        // quota accounting for a live file on disk.
        let mut needs_recheck: Vec<(ColdCacheKey, String)> = Vec::new();
        for (key, file_name) in &to_stat {
            match self.shared.root.stat_identity_result(file_name) {
                Ok((_, EntryKind::Regular)) => {}
                Ok((_, EntryKind::Directory | EntryKind::Other)) => {
                    needs_recheck.push((*key, file_name.clone()));
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    needs_recheck.push((*key, file_name.clone()));
                }
                Err(_) => {
                    if !outcome.missing.contains(key) && !outcome.unverified.contains(key) {
                        outcome.unverified.push(*key);
                    }
                }
            }
        }

        if !needs_recheck.is_empty() {
            if let Ok(mut index) = self.shared.index.lock() {
                for (key, file_name) in needs_recheck {
                    match self.shared.root.stat_identity_result(&file_name) {
                        Ok((_, EntryKind::Regular)) => {}
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            if index
                                .entries
                                .get(&key)
                                .is_some_and(|entry| entry.file_name == file_name)
                                && let Some(entry) = index.entries.remove(&key)
                            {
                                index.total_bytes = index.total_bytes.saturating_sub(entry.size);
                            }
                            outcome.unverified.retain(|&k| k != key);
                            if !outcome.missing.contains(&key) {
                                outcome.missing.push(key);
                            }
                        }
                        Ok((_, kind)) => {
                            if clear_entry(&self.shared.root, &file_name, kind) {
                                if index
                                    .entries
                                    .get(&key)
                                    .is_some_and(|entry| entry.file_name == file_name)
                                    && let Some(entry) = index.entries.remove(&key)
                                {
                                    index.total_bytes =
                                        index.total_bytes.saturating_sub(entry.size);
                                }
                                outcome.unverified.retain(|&k| k != key);
                                if !outcome.missing.contains(&key) {
                                    outcome.missing.push(key);
                                }
                            } else if !outcome.missing.contains(&key)
                                && !outcome.unverified.contains(&key)
                            {
                                outcome.unverified.push(key);
                            }
                        }
                        Err(_) => {
                            if !outcome.missing.contains(&key) && !outcome.unverified.contains(&key)
                            {
                                outcome.unverified.push(key);
                            }
                        }
                    }
                }
            } else {
                for (key, _) in needs_recheck {
                    if !outcome.missing.contains(&key) && !outcome.unverified.contains(&key) {
                        outcome.unverified.push(key);
                    }
                }
            }
        }

        outcome
    }

    /// The sidecar `key` of `group`, read through the same checks as
    /// [`Self::load_sidecar`] (identity, ABI, checksum, at most `max_bytes`
    /// read) except the layout, which the caller compares itself. A failed
    /// read is a miss that removes the object.
    pub fn load_object(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        group: ColdGroup,
        max_bytes: u64,
    ) -> Option<ColdSidecar> {
        if group == ColdGroup::Kv {
            return None;
        }
        self.load_object_bounded(key, group, max_bytes, |bytes| {
            decode_sidecar(bytes, key, fingerprint, group)
        })
    }

    /// Queues `object` for the writer, waiting until `deadline` for a slot;
    /// the object comes back when none freed.
    pub fn offer(
        &self,
        object: ColdObject,
        deadline: Instant,
    ) -> Result<Option<ColdObject>, String> {
        match &object {
            ColdObject::Block(block) => block.validate()?,
            ColdObject::Sidecar(sidecar) => sidecar.validate()?,
        }
        let mut job = object.into_job();
        loop {
            match self.try_send_block_lane(job).map_err(|refused| *refused) {
                Ok(()) => {
                    self.shared.stats.enqueued.fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err("cold-cache writer stopped".to_string());
                }
                Err(TrySendError::Full(returned)) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Ok(ColdObject::from_job(returned));
                    }
                    job = returned;
                    std::thread::sleep(Duration::from_millis(1).min(remaining));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!("mlx-hybrid-{tag}-{}-{nanos}", std::process::id()))
    }

    fn sidecar(group: ColdGroup, seed: u32, bytes: usize) -> ColdSidecar {
        let fingerprint = ColdCacheFingerprint::from_components([b"hybrid".as_slice()]);
        let key = ColdCacheKey::chain(group, fingerprint, None, &[seed; 32], &[], 0, 0);
        ColdSidecar {
            key,
            fingerprint,
            layout: ColdSidecarLayout {
                group,
                boundary_tokens: 32,
                num_layers: 1,
                tensors_per_layer: 1,
                dtype: "u8".to_string(),
                dims: vec![2, 1, 32],
                bytes_per_tensor: bytes,
            },
            tensors: vec![vec![seed as u8; bytes]],
        }
    }

    fn state(
        manager: &ColdCacheManager,
        group: ColdGroup,
        seed: u32,
        bytes: usize,
    ) -> ColdCacheKey {
        let sidecar = sidecar(group, seed, bytes);
        let key = sidecar.key;
        assert_eq!(manager.enqueue_sidecar(sidecar), Ok(true));
        assert!(manager.drain(Duration::from_secs(10)));
        key
    }

    /// An offered object goes through the block lane's count: once the
    /// writer took it the lane has room again, and the object is indexed.
    /// Mutation: `offer` sends on the raw channel → red (the writer's take
    /// underflows the count, so the lane never has room).
    #[test]
    fn an_offer_keeps_the_block_lane_count() {
        let dir = root("offer");
        let manager = ColdCacheManager::open_at(dir.clone(), 1 << 30, 0, 4).unwrap();
        let object = sidecar(ColdGroup::HybridDraft, 9, 64);
        let key = object.key;
        let deadline = Instant::now() + Duration::from_secs(10);
        assert!(matches!(
            manager.offer(ColdObject::Sidecar(object), deadline),
            Ok(None)
        ));
        assert!(manager.drain(Duration::from_secs(10)));
        assert!(manager.has_block_room());
        assert!(manager.contains_in(&key, ColdGroup::HybridDraft));
        let _ = fs::remove_dir_all(dir);
    }

    /// A family object under the store's one quota: a touch makes it the
    /// newest, so a write that needs room takes an object used before it; a
    /// read of another group or a smaller bound is a miss that removes it,
    /// and a removal frees its file and its bytes.
    /// Mutation: `touch` leaves the recency alone → red (the touched object
    /// is the one evicted).
    #[test]
    fn a_family_object_is_touched_read_and_removed() {
        let probe = root("probe");
        let one = {
            let manager = ColdCacheManager::open_at(probe.clone(), 1 << 30, 0, 4).unwrap();
            state(&manager, ColdGroup::HybridDraft, 9, 100);
            manager.total_bytes()
        };
        let _ = fs::remove_dir_all(probe);
        let dir = root("touch");
        let manager = ColdCacheManager::open_at(dir.clone(), one * 5 / 2, 0, 4).unwrap();
        let first = state(&manager, ColdGroup::HybridDraft, 1, 100);
        let second = state(&manager, ColdGroup::HybridDraft, 2, 100);
        manager.touch(&[first]);
        let third = state(&manager, ColdGroup::HybridDraft, 3, 100);
        assert!(manager.contains_in(&first, ColdGroup::HybridDraft));
        assert!(!manager.contains_in(&second, ColdGroup::HybridDraft));
        assert!(manager.contains_in(&third, ColdGroup::HybridDraft));
        let fingerprint = ColdCacheFingerprint::from_components([b"hybrid".as_slice()]);
        assert!(
            manager
                .load_object(first, fingerprint, ColdGroup::HybridDraft, 1 << 20)
                .is_some()
        );
        assert!(
            manager
                .load_object(first, fingerprint, ColdGroup::HybridDraft, 50)
                .is_none(),
            "a read past the bound is a miss"
        );
        assert!(!manager.contains_in(&first, ColdGroup::HybridDraft));
        let other = state(&manager, ColdGroup::ConvState, 4, 100);
        assert!(!manager.remove_object(other, ColdGroup::HybridDraft));
        let before = manager.total_bytes();
        assert!(manager.remove_object(third, ColdGroup::HybridDraft));
        assert!(!manager.contains_in(&third, ColdGroup::HybridDraft));
        assert!(manager.total_bytes() < before);
        assert!(manager.contains_in(&other, ColdGroup::ConvState));
        let _ = fs::remove_dir_all(dir);
    }

    /// `touch_on_disk` updates the backing file's on-disk `mtime` so a restart
    /// (`rebuild_index`) preserves the touched object as newer than objects
    /// written after it, preventing quota eviction from dropping it first.
    #[test]
    fn touch_on_disk_persists_mtime_and_lru_order_across_reopen() {
        let probe = root("touch-disk-probe");
        let one = {
            let manager = ColdCacheManager::open_at(probe.clone(), 1 << 30, 0, 4).unwrap();
            state(&manager, ColdGroup::HybridDraft, 9, 100);
            manager.total_bytes()
        };
        let _ = fs::remove_dir_all(probe);

        let dir = root("touch-disk");
        let quota = one * 5 / 2;
        let (first, second) = {
            let manager = ColdCacheManager::open_at(dir.clone(), quota, 0, 4).unwrap();
            let first = state(&manager, ColdGroup::HybridDraft, 1, 100);
            let second = state(&manager, ColdGroup::HybridDraft, 2, 100);
            // Force `first` strictly older than `second` on disk, then refresh
            // `first` with `touch_on_disk`.
            assert!(manager.set_modified(&first, 1_000_000_000));
            assert!(manager.set_modified(&second, 2_000_000_000));
            manager.touch_on_disk(&first);
            (first, second)
        };

        // Reopen from disk so `rebuild_index` initializes `last_access` solely
        // from on-disk `mtime`.
        let reopened = ColdCacheManager::open_at(dir.clone(), quota, 0, 4).unwrap();
        let first_mtime = reopened.modified(&first).expect("first indexed on reopen");
        let second_mtime = reopened
            .modified(&second)
            .expect("second indexed on reopen");
        assert!(
            first_mtime > second_mtime,
            "touch_on_disk must persist a newer on-disk mtime ({first_mtime} vs {second_mtime})"
        );

        let third = state(&reopened, ColdGroup::HybridDraft, 3, 100);
        assert!(
            reopened.contains_in(&first, ColdGroup::HybridDraft),
            "on-disk touched object must survive restart quota eviction"
        );
        assert!(
            !reopened.contains_in(&second, ColdGroup::HybridDraft),
            "older untouched object must be evicted first after restart"
        );
        assert!(reopened.contains_in(&third, ColdGroup::HybridDraft));
        drop(reopened);
        let _ = fs::remove_dir_all(dir);
    }
}
