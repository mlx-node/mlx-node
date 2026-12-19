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

/// Outcome of [`ColdCacheManager::offer_tracked`].
pub enum ColdOfferOutcome {
    /// Accepted onto the block lane with strictly increasing writer sequence
    /// `seq`. Once [`ColdCacheManager::block_writer_completed_seq`] reaches
    /// `>= seq`, the writer has completely finished processing this job
    /// (published into the in-memory index, failed, or refused on shutdown).
    Accepted(u64),
    /// No queue slot freed before the deadline; the unconsumed object is
    /// returned unchanged so the caller can retry without losing data.
    Refused(ColdObject),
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
            let mut last_seg: Option<u64> = None;
            let mut seg_ids: Vec<u64> = Vec::new();
            for key in keys {
                if let Some(entry) = index.entries.get_mut(key) {
                    entry.last_access = tick;
                    if let Some(loc) = entry.segment
                        && last_seg != Some(loc.seg_id)
                    {
                        last_seg = Some(loc.seg_id);
                        seg_ids.push(loc.seg_id);
                    }
                }
            }
            for seg_id in seg_ids {
                index.segments.touch_segment(seg_id, tick);
            }
        }
    }

    /// Atomically verifies that every `(key, group)` in `checks` is indexed
    /// AND backed by a live regular file (or live `.coldseg` segment) on disk,
    /// refreshing LRU recency on all of them when the full set is intact.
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
        // (per-object file or `.coldseg` segment) between index lookup,
        // backing-file stat, and LRU touch.
        let _hold = self.hold_keys(checks.iter().map(|(key, _)| *key).collect());

        type SegmentMember = (ColdCacheKey, segment::SegmentLocation);
        let mut to_stat: Vec<(ColdCacheKey, String)> = Vec::new();
        let mut to_stat_segments: HashMap<u64, (String, Arc<File>, Vec<SegmentMember>)> =
            HashMap::new();
        {
            let Ok(mut index) = self.shared.index.lock() else {
                for &(key, _) in checks {
                    if !outcome.unverified.contains(&key) {
                        outcome.unverified.push(key);
                    }
                }
                return outcome;
            };
            let mut orphan_seg_keys: Vec<ColdCacheKey> = Vec::new();
            for &(key, group) in checks {
                match index.entries.get(&key) {
                    Some(entry) if entry.group == group => {
                        if let Some(loc) = entry.segment {
                            if let Some(seg) = index.segments.segments.get(&loc.seg_id) {
                                to_stat_segments
                                    .entry(loc.seg_id)
                                    .or_insert_with(|| {
                                        (seg.file_name.clone(), Arc::clone(&seg.file), Vec::new())
                                    })
                                    .2
                                    .push((key, loc));
                            } else {
                                orphan_seg_keys.push(key);
                                if !outcome.missing.contains(&key) {
                                    outcome.missing.push(key);
                                }
                            }
                        } else {
                            to_stat.push((key, entry.file_name.clone()));
                        }
                    }
                    _ => {
                        if !outcome.missing.contains(&key) {
                            outcome.missing.push(key);
                        }
                    }
                }
            }
            for key in orphan_seg_keys {
                index.remove_entry(&key);
            }
            if outcome.missing.is_empty() {
                let tick = now_tick();
                for &(key, _) in checks {
                    if let Some(entry) = index.entries.get_mut(&key) {
                        entry.last_access = tick;
                    }
                }
                for &seg_id in to_stat_segments.keys() {
                    index.segments.touch_segment(seg_id, tick);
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

        let mut needs_recheck_segments: Vec<(u64, String, Vec<SegmentMember>)> = Vec::new();
        let mut needs_recheck_truncated: Vec<SegmentMember> = Vec::new();
        for (seg_id, (file_name, seg_file, members)) in to_stat_segments {
            match self.shared.root.stat_identity_result(&file_name) {
                Ok((path_id, EntryKind::Regular)) => {
                    let intact = aligned_io::file_is_still_linked(&seg_file)
                        && open_identity(&seg_file).is_none_or(|open_id| open_id == path_id);
                    if !intact {
                        needs_recheck_segments.push((seg_id, file_name, members));
                    } else {
                        match seg_file.metadata() {
                            Ok(meta) => {
                                let file_len = meta.len();
                                for (key, loc) in members {
                                    if loc.offset.saturating_add(loc.slot_bytes) > file_len {
                                        needs_recheck_truncated.push((key, loc));
                                    }
                                }
                            }
                            Err(_) => {
                                for (key, _) in members {
                                    if !outcome.missing.contains(&key)
                                        && !outcome.unverified.contains(&key)
                                    {
                                        outcome.unverified.push(key);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok((_, EntryKind::Directory | EntryKind::Other)) => {
                    needs_recheck_segments.push((seg_id, file_name, members));
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    needs_recheck_segments.push((seg_id, file_name, members));
                }
                Err(_) => {
                    for (key, _) in members {
                        if !outcome.missing.contains(&key) && !outcome.unverified.contains(&key) {
                            outcome.unverified.push(key);
                        }
                    }
                }
            }
        }

        if !needs_recheck.is_empty()
            || !needs_recheck_segments.is_empty()
            || !needs_recheck_truncated.is_empty()
        {
            if let Ok(mut index) = self.shared.index.lock() {
                for (key, file_name) in needs_recheck {
                    match self.shared.root.stat_identity_result(&file_name) {
                        Ok((_, EntryKind::Regular)) => {}
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            if index.entries.get(&key).is_some_and(|entry| {
                                entry.segment.is_none() && entry.file_name == file_name
                            }) && let Some(entry) = index.remove_entry(&key)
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
                                if index.entries.get(&key).is_some_and(|entry| {
                                    entry.segment.is_none() && entry.file_name == file_name
                                }) && let Some(entry) = index.remove_entry(&key)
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

                for (seg_id, file_name, members) in needs_recheck_segments {
                    let Some(seg_file) = index
                        .segments
                        .segments
                        .get(&seg_id)
                        .map(|seg| Arc::clone(&seg.file))
                    else {
                        for (key, loc) in members {
                            if index
                                .entries
                                .get(&key)
                                .is_some_and(|e| e.segment == Some(loc))
                            {
                                index.remove_entry(&key);
                            }
                            outcome.unverified.retain(|&k| k != key);
                            if !outcome.missing.contains(&key) {
                                outcome.missing.push(key);
                            }
                        }
                        continue;
                    };
                    match self.shared.root.stat_identity_result(&file_name) {
                        Ok((path_id, EntryKind::Regular)) => {
                            let intact = aligned_io::file_is_still_linked(&seg_file)
                                && open_identity(&seg_file)
                                    .is_none_or(|open_id| open_id == path_id);
                            if intact {
                                match seg_file.metadata() {
                                    Ok(meta) => {
                                        let file_len = meta.len();
                                        for (key, loc) in members {
                                            if loc.offset.saturating_add(loc.slot_bytes) > file_len
                                            {
                                                if index
                                                    .entries
                                                    .get(&key)
                                                    .is_some_and(|e| e.segment == Some(loc))
                                                {
                                                    index.remove_entry(&key);
                                                    let reclaimed = index
                                                        .segments
                                                        .remove_live_key_and_reap_dead(
                                                            loc.seg_id,
                                                            &key,
                                                            |seg| {
                                                                try_unlink_verified_segment(
                                                                    Some(&self.shared),
                                                                    &self.shared.root,
                                                                    seg,
                                                                )
                                                            },
                                                        );
                                                    index.total_bytes =
                                                        index.total_bytes.saturating_sub(reclaimed);
                                                }
                                                outcome.unverified.retain(|&k| k != key);
                                                if !outcome.missing.contains(&key) {
                                                    outcome.missing.push(key);
                                                }
                                            }
                                        }
                                    }
                                    Err(_) => {
                                        for (key, _) in members {
                                            if !outcome.missing.contains(&key)
                                                && !outcome.unverified.contains(&key)
                                            {
                                                outcome.unverified.push(key);
                                            }
                                        }
                                    }
                                }
                            } else {
                                // Never drop a segment while the writer holds
                                // `active_seg_busy` for an in-flight append;
                                // the writer will detect the unlinked segment
                                // and abandon it cleanly upon re-acquiring the
                                // index lock.
                                if !index.segments.is_busy_active(seg_id) {
                                    drop_missing_segment(&mut index, seg_id);
                                }
                                for (key, _) in members {
                                    outcome.unverified.retain(|&k| k != key);
                                    if !outcome.missing.contains(&key) {
                                        outcome.missing.push(key);
                                    }
                                }
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            if !index.segments.is_busy_active(seg_id) {
                                drop_missing_segment(&mut index, seg_id);
                            }
                            for (key, _) in members {
                                outcome.unverified.retain(|&k| k != key);
                                if !outcome.missing.contains(&key) {
                                    outcome.missing.push(key);
                                }
                            }
                        }
                        Ok((_, kind)) => {
                            if !index.segments.is_busy_active(seg_id)
                                && clear_entry(&self.shared.root, &file_name, kind)
                            {
                                drop_missing_segment(&mut index, seg_id);
                                for (key, _) in members {
                                    outcome.unverified.retain(|&k| k != key);
                                    if !outcome.missing.contains(&key) {
                                        outcome.missing.push(key);
                                    }
                                }
                            } else {
                                for (key, _) in members {
                                    if !outcome.missing.contains(&key)
                                        && !outcome.unverified.contains(&key)
                                    {
                                        outcome.unverified.push(key);
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            for (key, _) in members {
                                if !outcome.missing.contains(&key)
                                    && !outcome.unverified.contains(&key)
                                {
                                    outcome.unverified.push(key);
                                }
                            }
                        }
                    }
                }

                for (key, loc) in needs_recheck_truncated {
                    if !index
                        .entries
                        .get(&key)
                        .is_some_and(|e| e.segment == Some(loc))
                    {
                        continue;
                    }
                    let truncated = index.segments.segments.get(&loc.seg_id).is_none_or(|seg| {
                        seg.file
                            .metadata()
                            .ok()
                            .is_some_and(|m| m.len() < loc.offset.saturating_add(loc.slot_bytes))
                    });
                    if truncated {
                        index.remove_entry(&key);
                        let reclaimed =
                            index
                                .segments
                                .remove_live_key_and_reap_dead(loc.seg_id, &key, |seg| {
                                    try_unlink_verified_segment(
                                        Some(&self.shared),
                                        &self.shared.root,
                                        seg,
                                    )
                                });
                        index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
                        outcome.unverified.retain(|&k| k != key);
                        if !outcome.missing.contains(&key) {
                            outcome.missing.push(key);
                        }
                    }
                }
            } else {
                for (key, _) in needs_recheck {
                    if !outcome.missing.contains(&key) && !outcome.unverified.contains(&key) {
                        outcome.unverified.push(key);
                    }
                }
                for (_, _, members) in needs_recheck_segments {
                    for (key, _) in members {
                        if !outcome.missing.contains(&key) && !outcome.unverified.contains(&key) {
                            outcome.unverified.push(key);
                        }
                    }
                }
                for (key, _) in needs_recheck_truncated {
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
        match self.offer_tracked(object, deadline)? {
            ColdOfferOutcome::Accepted(_) => Ok(None),
            ColdOfferOutcome::Refused(returned) => Ok(Some(returned)),
        }
    }

    /// Like [`Self::offer`], returning the accepted job's monotonic block-lane
    /// writer sequence number so callers can observe lock-free completion via
    /// [`Self::block_writer_completed_seq`] without submitting barriers or
    /// clearing the writer's durability failure latch.
    pub fn offer_tracked(
        &self,
        object: ColdObject,
        deadline: Instant,
    ) -> Result<ColdOfferOutcome, String> {
        match &object {
            ColdObject::Block(block) => block.validate()?,
            ColdObject::Sidecar(sidecar) => sidecar.validate()?,
        }
        let mut job = match self
            .try_send_block_lane_detailed(object.into_job())
            .map_err(|refused| *refused)
        {
            Ok(seq) => {
                self.shared.stats.enqueued.fetch_add(1, Ordering::Relaxed);
                return Ok(ColdOfferOutcome::Accepted(seq));
            }
            Err(BlockLaneSendErr::Disconnected(_)) => {
                return Err("cold-cache writer stopped".to_string());
            }
            Err(
                BlockLaneSendErr::StagingFull(returned) | BlockLaneSendErr::ChannelFull(returned),
            ) => {
                if deadline.saturating_duration_since(Instant::now()).is_zero() {
                    let Some(returned) = ColdObject::from_job(returned) else {
                        return Err("cold-cache offer returned unexpected job variant".to_string());
                    };
                    return Ok(ColdOfferOutcome::Refused(returned));
                }
                returned
            }
        };
        loop {
            let seen = self.shared.slot_epochs();
            match self
                .try_send_block_lane_detailed(job)
                .map_err(|refused| *refused)
            {
                Ok(seq) => {
                    self.shared.stats.enqueued.fetch_add(1, Ordering::Relaxed);
                    return Ok(ColdOfferOutcome::Accepted(seq));
                }
                Err(BlockLaneSendErr::Disconnected(_)) => {
                    return Err("cold-cache writer stopped".to_string());
                }
                Err(BlockLaneSendErr::StagingFull(returned)) => {
                    if !self.shared.wait_staging_freed_since(seen, deadline) {
                        let Some(returned) = ColdObject::from_job(returned) else {
                            return Err(
                                "cold-cache offer returned unexpected job variant".to_string()
                            );
                        };
                        return Ok(ColdOfferOutcome::Refused(returned));
                    }
                    job = returned;
                }
                Err(BlockLaneSendErr::ChannelFull(returned)) => {
                    if !self.shared.wait_channel_freed_since(seen, deadline) {
                        let Some(returned) = ColdObject::from_job(returned) else {
                            return Err(
                                "cold-cache offer returned unexpected job variant".to_string()
                            );
                        };
                        return Ok(ColdOfferOutcome::Refused(returned));
                    }
                    job = returned;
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

    #[test]
    fn verify_live_and_touch_handles_segmented_entries_and_missing_segment() {
        let dir = root("seg-verify");
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 1 << 20,
        };
        let manager = ColdCacheManager::open_at_with_mode(dir.clone(), 1 << 30, 0, 8, mode)
            .expect("open segmented manager");
        let fp = ColdCacheFingerprint::from_components([b"hybrid-seg".as_slice()]);
        let layout = ColdCacheLayout {
            block_size: 16,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 8,
            cache_dtype: "Int8".to_string(),
            key_bytes_per_layer: 160,
            value_bytes_per_layer: 144,
        };
        let make_kv = |seed: u32| {
            let tokens: Vec<u32> = (0..16).map(|i| seed * 16 + i).collect();
            ColdCacheBlock {
                key: ColdCacheKey::chain(ColdGroup::Kv, fp, None, &tokens, &[], 0, seed as usize),
                fingerprint: fp,
                tokens,
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![seed as u8; 160],
                    values: vec![!(seed as u8); 144],
                }],
            }
        };

        let kv0 = make_kv(1);
        let kv1 = make_kv(2);
        let (k0, k1) = (kv0.key, kv1.key);
        assert_eq!(manager.enqueue(kv0), Ok(true));
        assert_eq!(manager.enqueue(kv1), Ok(true));
        let sidecar_key = state(&manager, ColdGroup::HybridDraft, 7, 128);
        assert!(manager.drain(Duration::from_secs(10)));

        let (seg_id, seg_name, sidecar_name, sidecar_bytes) = {
            let idx = manager.shared.index.lock().unwrap();
            let loc = idx.entries.get(&k0).unwrap().segment.expect("segmented kv");
            let seg = idx.segments.segments.get(&loc.seg_id).unwrap();
            let sc = idx.entries.get(&sidecar_key).unwrap();
            (
                loc.seg_id,
                seg.file_name.clone(),
                sc.file_name.clone(),
                sc.size,
            )
        };
        assert!(manager.total_bytes() > sidecar_bytes);

        let checks = [
            (k0, ColdGroup::Kv),
            (k1, ColdGroup::Kv),
            (sidecar_key, ColdGroup::HybridDraft),
        ];
        let epoch_live = manager.removal_epoch().unwrap();
        let before_seg_ts = manager
            .shared
            .index
            .lock()
            .unwrap()
            .segments
            .segments
            .get(&seg_id)
            .unwrap()
            .max_last_access;
        let outcome = manager.verify_live_and_touch(&checks);
        assert!(
            outcome.is_live(),
            "all entries must verify live: {outcome:?}"
        );
        assert_eq!(manager.removal_epoch(), Some(epoch_live));
        let after_seg_ts = manager
            .shared
            .index
            .lock()
            .unwrap()
            .segments
            .segments
            .get(&seg_id)
            .unwrap()
            .max_last_access;
        assert!(
            after_seg_ts >= before_seg_ts,
            "verify_live_and_touch must touch containing segment"
        );

        // Externally unlink the `.coldseg` file; verify_live_and_touch must
        // report both KV keys missing, drop the dead segment, bump
        // `removal_epoch`, keep the sidecar, and leave `total_bytes()` equal to
        // the sidecar's exact byte size.
        fs::remove_file(dir.join(&seg_name)).unwrap();
        let after = manager.verify_live_and_touch(&checks);
        assert!(!after.is_live());
        assert!(after.unverified.is_empty());
        assert!(after.missing.contains(&k0));
        assert!(after.missing.contains(&k1));
        assert!(!after.missing.contains(&sidecar_key));
        assert!(!manager.contains(&k0));
        assert!(!manager.contains(&k1));
        assert!(manager.contains_in(&sidecar_key, ColdGroup::HybridDraft));
        assert_eq!(manager.total_bytes(), sidecar_bytes);
        let epoch_after_seg = manager.removal_epoch().unwrap();
        assert!(
            epoch_after_seg > epoch_live,
            "dropping a missing segment via verify_live_and_touch must bump removal_epoch"
        );
        assert!(
            manager
                .shared
                .index
                .lock()
                .unwrap()
                .segments
                .segments
                .is_empty()
        );

        // Externally unlink the standalone sidecar file; verify_live_and_touch
        // must prune it and bump `removal_epoch` again so memoized intact checks
        // never serve a stale `true`.
        fs::remove_file(dir.join(&sidecar_name)).unwrap();
        let after_sidecar = manager.verify_live_and_touch(&[(sidecar_key, ColdGroup::HybridDraft)]);
        assert!(!after_sidecar.is_live());
        assert_eq!(after_sidecar.missing, vec![sidecar_key]);
        assert!(!manager.contains_in(&sidecar_key, ColdGroup::HybridDraft));
        assert_eq!(manager.total_bytes(), 0);
        assert!(
            manager.removal_epoch().unwrap() > epoch_after_seg,
            "pruning a missing standalone file via verify_live_and_touch must bump removal_epoch"
        );

        let _ = fs::remove_dir_all(dir);
    }
}
