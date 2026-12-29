//! What a load that moves another store's objects into its own needs of the
//! manager and of the source's reader: a tracked write of a block made on
//! the host, a read back that leaves the object's time alone, an object's
//! time set to its source's, room made only among objects older than a
//! given time, a device flush before a source object goes, and that
//! object's removal.

use std::collections::HashSet;
use std::fs::FileTimes;
use std::io::Read;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant, UNIX_EPOCH};

use sha2::Digest;

use super::aligned_io;
use super::segment;
use super::source_reader::{SourceKvLookup, block_bound};
use super::{
    ColdCacheBlock, ColdCacheFingerprint, ColdCacheKey, ColdCacheLayout, ColdCacheManager,
    ColdGroup, ColdSourceReader, ColdStateLabel, ColdStateLayout, Landed, MakeRoom, ObjectRead,
    STATE_LABEL_HEADER_CAP, TrackedBlock, WriteJob, clear_key, clear_segment, decode_block,
    decode_segment_record, entry_gone, held_keys, hex_encode, now_tick, object_file_name,
    open_identity, read_state_header, state_checksum_prefix,
};

/// Bytes of a state payload checked per read.
const STATE_READ_CHUNK: usize = 1 << 20;

/// What a source directory holds under a block's key.
#[derive(Debug)]
pub enum ColdSourceBlock {
    Read(Box<ColdCacheBlock>),
    /// No object of that name.
    Absent,
    /// An object a restore's decode refuses: it comes back for nobody.
    Damaged,
    /// An object that is sound, or could not be judged, and is not a block
    /// of the expected layout: nothing is known about what it holds.
    Foreign,
}

impl ColdSourceReader {
    /// The KV block for `key` as a restore decodes it, with the reason when
    /// it does not come back as a block of `expected`.
    pub fn probe_block(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        expected: &ColdCacheLayout,
    ) -> ColdSourceBlock {
        let Some(bound) = block_bound(expected) else {
            return ColdSourceBlock::Foreign;
        };
        match self.lookup_kv(&key) {
            SourceKvLookup::Segment(rec) => {
                if rec.payload_len > bound {
                    return ColdSourceBlock::Foreign;
                }
                let Ok(slot_usize) = usize::try_from(rec.slot_bytes) else {
                    return ColdSourceBlock::Foreign;
                };
                let file = match self.root().open_existing(&rec.file_name) {
                    Ok(file) => file,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        return ColdSourceBlock::Absent;
                    }
                    Err(_) => return ColdSourceBlock::Foreign,
                };
                let Ok(mut buf) = aligned_io::AlignedIoBuf::new(slot_usize) else {
                    return ColdSourceBlock::Foreign;
                };
                if let Err(err) = aligned_io::pread_exact(
                    &file,
                    rec.offset,
                    &mut buf.as_mut_slice()[..slot_usize],
                ) {
                    return if err.kind() == std::io::ErrorKind::UnexpectedEof {
                        ColdSourceBlock::Damaged
                    } else {
                        ColdSourceBlock::Foreign
                    };
                }
                match decode_segment_record(
                    &buf.as_slice()[..slot_usize],
                    key,
                    fingerprint,
                    rec.payload_len,
                    rec.slot_bytes,
                ) {
                    Ok(block) if block.layout == *expected => {
                        ColdSourceBlock::Read(Box::new(block))
                    }
                    Ok(_) => ColdSourceBlock::Foreign,
                    Err(_) => ColdSourceBlock::Damaged,
                }
            }
            SourceKvLookup::Absent => ColdSourceBlock::Absent,
            SourceKvLookup::PerObject => {
                let file = match self
                    .root()
                    .open_existing(&object_file_name(&key, ColdGroup::Kv))
                {
                    Ok(file) => file,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        return ColdSourceBlock::Absent;
                    }
                    Err(_) => return ColdSourceBlock::Foreign,
                };
                let mut bytes = Vec::new();
                if file
                    .take(bound.saturating_add(1))
                    .read_to_end(&mut bytes)
                    .is_err()
                    || bytes.len() as u64 > bound
                {
                    return ColdSourceBlock::Foreign;
                }
                match decode_block(&bytes, key, fingerprint) {
                    Ok(block) if block.layout == *expected => {
                        ColdSourceBlock::Read(Box::new(block))
                    }
                    Ok(_) => ColdSourceBlock::Foreign,
                    Err(_) => ColdSourceBlock::Damaged,
                }
            }
        }
    }

    /// Takes the object for `key` out of the directory, the one call of a
    /// reader that changes it: only for an object whose rows another store
    /// holds. True when no object of that name is left.
    pub fn remove_moved(&self, key: ColdCacheKey, group: ColdGroup) -> bool {
        if group == ColdGroup::Kv
            && let Some(removed) = self.remove_moved_kv(key)
        {
            return removed;
        }
        entry_gone(self.root().unlink(&object_file_name(&key, group)))
    }
}

impl ColdCacheManager {
    /// [`Self::capture_and_enqueue_tracked`] for a block made on the host:
    /// the writer reports it as [`Landed::Block`] on `done`. `Ok(false)`: no
    /// queue slot until `deadline`, a `queue_drops`, nothing is written.
    pub fn enqueue_tracked(
        &self,
        block: ColdCacheBlock,
        room: MakeRoom,
        deadline: Instant,
        done: Sender<Landed>,
    ) -> Result<bool, String> {
        self.enqueue_tracked_with_guard(block, room, deadline, done, None)
    }

    /// [`Self::capture_and_enqueue_tracked_with_guard`] for a block made on
    /// the host: carries an optional [`super::TrackedChainGuard`] until the
    /// writer retires the block.
    pub fn enqueue_tracked_with_guard(
        &self,
        block: ColdCacheBlock,
        room: MakeRoom,
        deadline: Instant,
        done: Sender<Landed>,
        guard: Option<Arc<super::TrackedChainGuard>>,
    ) -> Result<bool, String> {
        block.validate()?;
        if !self.takes_tracked_writes() {
            return Err("cold-cache tracked writes stopped after a failed write".to_string());
        }
        if guard.as_ref().is_some_and(|g| g.is_cancelled()) {
            return Ok(false);
        }
        if !self.wait_block_room(deadline)? {
            self.shared
                .stats
                .queue_drops
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        self.send_before(
            WriteJob::Tracked(Box::new(TrackedBlock {
                block,
                room,
                done,
                guard,
            })),
            deadline,
        )
    }

    /// The block for `key` as a restore decodes it, its time and the reuse
    /// counters left alone; `None` unless its layout is `expected`. A
    /// damaged object goes, as after any failed load.
    pub fn read_back(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        expected: &ColdCacheLayout,
    ) -> Option<ColdCacheBlock> {
        self.read_block_of(key, fingerprint, expected, false)
    }

    /// [`Self::read_back`] as a restore's use of the block: its time moves
    /// to now, as a restored block's does, so it leaves the tier no sooner
    /// than the blocks restored with it, and it counts as a hit.
    pub fn load_with_layout(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        expected: &ColdCacheLayout,
    ) -> Option<ColdCacheBlock> {
        let block = self.read_block_of(key, fingerprint, expected, true)?;
        self.shared.stats.hits.fetch_add(1, Ordering::Relaxed);
        self.shared
            .stats
            .bytes_restored
            .fetch_add(block.encoded_len(), Ordering::Relaxed);
        Some(block)
    }

    fn read_block_of(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        expected: &ColdCacheLayout,
        touch: bool,
    ) -> Option<ColdCacheBlock> {
        let bound = block_bound(expected)?;
        let seg_lookup = self.shared.index.lock().ok().and_then(|index| {
            let entry = index.entries.get(&key)?;
            if entry.group != ColdGroup::Kv {
                return None;
            }
            let loc = entry.segment?;
            let seg = index.segments.segments.get(&loc.seg_id)?;
            Some((loc, Arc::clone(&seg.file)))
        });
        if let Some((loc, seg_file)) = seg_lookup {
            if loc.payload_len > bound {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let Ok(slot_usize) = usize::try_from(loc.slot_bytes) else {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let Ok(mut buf) = aligned_io::AlignedIoBuf::new(slot_usize) else {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let read_res = aligned_io::pread_exact(
                &seg_file,
                loc.offset,
                &mut buf.as_mut_slice()[..slot_usize],
            );
            aligned_io::fadvise_dontneed(&seg_file, loc.offset, loc.slot_bytes);
            if read_res.is_err() {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let slice = &buf.as_slice()[..slot_usize];
            match decode_segment_record(slice, key, fingerprint, loc.payload_len, loc.slot_bytes) {
                Ok(block) if block.layout == *expected => {
                    if touch {
                        let touched = now_tick();
                        if let Ok(mut index) = self.shared.index.lock() {
                            if let Some(entry) = index.entries.get_mut(&key)
                                && entry.segment == Some(loc)
                            {
                                entry.last_access = touched;
                            }
                            index.segments.touch_segment(loc.seg_id, touched);
                        }
                    }
                    return Some(block);
                }
                Ok(_) => {
                    self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                Err(_) => {
                    self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                    self.shared
                        .stats
                        .corruptions
                        .fetch_add(1, Ordering::Relaxed);
                    self.prune_corrupt_segment_key(key, loc);
                    return None;
                }
            }
        }
        self.load_object_with(key, ColdGroup::Kv, touch, |file| {
            let mut bytes = Vec::new();
            if file
                .take(bound.saturating_add(1))
                .read_to_end(&mut bytes)
                .is_err()
                || bytes.len() as u64 > bound
            {
                return ObjectRead::Corrupt;
            }
            match decode_block(&bytes, key, fingerprint) {
                Ok(block) if block.layout == *expected => ObjectRead::Ok(block),
                Ok(_) => ObjectRead::Mismatch,
                Err(_) => ObjectRead::Corrupt,
            }
        })
    }

    /// The state object for `key` carries `layout` and `label`, its bytes
    /// hash to its header's checksum and, with `payload`, are that payload.
    /// Its time is left alone; a damaged object goes.
    pub fn state_reads_back(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        layout: &ColdStateLayout,
        label: &ColdStateLabel,
        payload: Option<&[u8]>,
    ) -> bool {
        self.load_object_with(key, ColdGroup::DFlash2State, false, |file| {
            let Ok(header) = read_state_header(file, key, fingerprint, STATE_LABEL_HEADER_CAP)
            else {
                return ObjectRead::Corrupt;
            };
            if header.layout != *layout || header.label != *label {
                return ObjectRead::Mismatch;
            }
            let Some(bytes) = header
                .layout
                .payload_bytes()
                .and_then(|bytes| usize::try_from(bytes).ok())
            else {
                return ObjectRead::Corrupt;
            };
            if payload.is_some_and(|payload| payload.len() != bytes) {
                return ObjectRead::Mismatch;
            }
            let mut hasher = state_checksum_prefix(&header.layout, &header.label);
            let mut chunk = vec![0u8; STATE_READ_CHUNK.min(bytes.max(1))];
            let mut at = 0;
            let mut same = true;
            while at < bytes {
                let want = chunk.len().min(bytes - at);
                if file.read_exact(&mut chunk[..want]).is_err() {
                    return ObjectRead::Corrupt;
                }
                hasher.update(&chunk[..want]);
                same &= payload.is_none_or(|payload| payload[at..at + want] == chunk[..want]);
                at += want;
            }
            let mut tail = [0u8; 1];
            if !matches!(file.read(&mut tail), Ok(0))
                || hex_encode(&hasher.finalize()) != header.checksum
            {
                return ObjectRead::Corrupt;
            }
            if same {
                ObjectRead::Ok(())
            } else {
                ObjectRead::Mismatch
            }
        })
        .is_some()
    }

    /// When `key`'s object was last used, in nanoseconds since the Unix
    /// epoch: what eviction orders it by.
    pub fn modified(&self, key: &ColdCacheKey) -> Option<u128> {
        self.shared
            .index
            .lock()
            .ok()?
            .entries
            .get(key)
            .map(|entry| entry.last_access)
    }

    /// Sets the time of `key`'s object, on disk and in the index, to
    /// `modified` nanoseconds since the Unix epoch: an object moved from
    /// another store keeps its place in the eviction order.
    pub fn set_modified(&self, key: &ColdCacheKey, modified: u128) -> bool {
        let Ok(nanos) = u64::try_from(modified) else {
            return false;
        };
        let when = UNIX_EPOCH + Duration::from_nanos(nanos);
        let normalized = when
            .duration_since(UNIX_EPOCH)
            .map_or(modified, |duration| duration.as_nanos());
        let is_segmented = {
            let Ok(index) = self.shared.index.lock() else {
                return false;
            };
            let Some(entry) = index.entries.get(key) else {
                return false;
            };
            entry.segment.is_some()
        };
        if is_segmented {
            // Canonical lock order: `seg_append_mu -> index`. Serialize with
            // segment appends / tombstone writes before rewriting the 16 KiB
            // record header page on disk so `set_modified` survives restart
            // (preserving moved-object eviction order across reopens).
            let Ok(_append_guard) = self.shared.seg_append_mu.lock() else {
                return false;
            };
            let Ok(mut index) = self.shared.index.lock() else {
                return false;
            };
            let Some(loc) = index.entries.get(key).and_then(|entry| entry.segment) else {
                return false;
            };
            let Some((seg_file_name, seg_id_opt)) = index
                .segments
                .segments
                .get(&loc.seg_id)
                .map(|seg| (seg.file_name.clone(), open_identity(&seg.file)))
            else {
                return false;
            };
            if index.segments.is_busy_active(loc.seg_id) {
                return false;
            }
            // Refuse to rewrite the on-disk record timestamp whenever a
            // surviving tombstone for `key` has `ts >= normalized` OR any
            // earlier surviving duplicate data record for `key` exists on disk
            // (so skewed clocks or backdating can never resurrect an obsolete
            // copy or let an older tombstone suppress this live key).
            let blocked_by_tombstone = index.segments.segments.values().any(|seg| {
                seg.tombstone_ts
                    .get(key)
                    .is_some_and(|&ts| ts >= normalized)
            });
            let blocked_by_earlier_copy = index.segments.has_earlier_data_record(key, loc.seg_id);
            if blocked_by_tombstone || blocked_by_earlier_copy {
                return false;
            }
            let Ok(rw_file) = self.shared.root.open_existing_rw(&seg_file_name) else {
                return false;
            };
            if seg_id_opt.is_some() && open_identity(&rw_file) != seg_id_opt {
                return false;
            }
            let Ok(mut page) = aligned_io::AlignedIoBuf::new(aligned_io::IO_ALIGN) else {
                return false;
            };
            if aligned_io::pread_exact(&rw_file, loc.offset, page.as_mut_slice()).is_err() {
                return false;
            }
            let valid_target = segment::parse_record_header(page.as_slice()).is_some_and(|h| {
                !h.is_tombstone
                    && h.key == *key
                    && h.payload_len == loc.payload_len
                    && h.slot_bytes == loc.slot_bytes
            });
            if !valid_target
                || !segment::rewrite_record_header_last_access(page.as_mut_slice(), normalized)
            {
                return false;
            }
            if aligned_io::pwrite_all(&rw_file, loc.offset, page.as_slice()).is_err() {
                return false;
            }
            aligned_io::fadvise_dontneed(&rw_file, loc.offset, aligned_io::IO_ALIGN as u64);
            if let Some(entry) = index.entries.get_mut(key) {
                entry.last_access = normalized;
            }
            let live_max = index
                .segments
                .segments
                .get(&loc.seg_id)
                .map(|seg| {
                    let entries_max = seg
                        .live_keys
                        .iter()
                        .filter_map(|k| index.entries.get(k))
                        .map(|e| e.last_access)
                        .max()
                        .unwrap_or(0);
                    let tomb_max = seg.tombstone_ts.values().copied().max().unwrap_or(0);
                    entries_max.max(tomb_max)
                })
                .unwrap_or(0);
            if let Some(seg) = index.segments.segments.get_mut(&loc.seg_id)
                && (!seg.live_keys.is_empty() || !seg.tombstone_ts.is_empty())
            {
                seg.max_last_access = live_max;
            }
            return true;
        }
        let Ok(mut index) = self.shared.index.lock() else {
            return false;
        };
        let Some(file_name) = index
            .entries
            .get(key)
            .and_then(|entry| entry.segment.is_none().then(|| entry.file_name.clone()))
        else {
            return false;
        };
        let Ok(file) = self.shared.root.open_existing(&file_name) else {
            return false;
        };
        if file.set_times(FileTimes::new().set_modified(when)).is_err() {
            return false;
        }
        drop(file);
        // On platforms whose filesystem timestamp resolution is coarser than
        // 1 ns (e.g. Windows NTFS 100 ns FILETIME), record the exact timestamp
        // that `when` carried to disk so in-memory ordering matches reopen.
        if let Some(entry) = index.entries.get_mut(key) {
            entry.last_access = normalized;
        }
        true
    }

    /// Makes room under the quota for `incoming` more bytes by clearing
    /// objects last used before `older_than`, oldest first, none of `keep`
    /// and none a restore holds. Nothing goes unless enough of them can;
    /// true when `incoming` fits afterwards.
    pub fn make_room_among_older(
        &self,
        incoming: u64,
        older_than: u128,
        keep: &HashSet<ColdCacheKey>,
    ) -> bool {
        let Ok(mut index) = self.shared.index.lock() else {
            return false;
        };
        let quota = self.shared.quota_bytes;
        let fits = |taken: u64| taken.saturating_add(incoming) <= quota;
        if fits(index.total_bytes) {
            return true;
        }

        let mut unclearable: HashSet<ColdCacheKey> = held_keys(&self.shared);
        unclearable.extend(keep.iter().copied());
        let mut unclearable_segs: HashSet<u64> = HashSet::new();

        // Eligible standalone (per-object) entries: `last_access < older_than`
        // and not kept/held.
        let standalone_reclaimable: u64 = index
            .entries
            .iter()
            .filter(|&(key, entry)| {
                entry.segment.is_none()
                    && entry.last_access < older_than
                    && !unclearable.contains(key)
            })
            .fold(0u64, |sum, (_, entry)| sum.saturating_add(entry.size));

        // Eligible `.coldseg` segments: not busy, and EVERY live key inside
        // the segment is `< older_than` and not kept/held. Compute exact
        // acyclic reclaimable bytes via topological peeling over
        // `tombstone_deps` so a tombstone segment covering a pinned older
        // segment (or a mutual cycle) is never counted as reclaimable.
        let seg_is_eligible = |index: &super::CacheIndex,
                               unclearable: &HashSet<ColdCacheKey>,
                               seg: &super::segment::SegmentMeta| {
            !index.segments.is_busy_active(seg.id)
                && seg.live_keys.iter().all(|k| {
                    !unclearable.contains(k)
                        && index
                            .entries
                            .get(k)
                            .is_none_or(|entry| entry.last_access < older_than)
                })
        };

        let seg_reclaimable: u64 = if index.segments.segments.is_empty() {
            0
        } else {
            let mut peeled: HashSet<u64> = HashSet::new();
            loop {
                let mut added = false;
                for seg in index.segments.segments.values() {
                    if peeled.contains(&seg.id) || !seg_is_eligible(&index, &unclearable, seg) {
                        continue;
                    }
                    let deps_clear = seg.tombstone_deps.iter().all(|dep| {
                        *dep == seg.id
                            || !index.segments.segments.contains_key(dep)
                            || peeled.contains(dep)
                    });
                    if deps_clear {
                        peeled.insert(seg.id);
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
            peeled
                .iter()
                .filter_map(|id| index.segments.segments.get(id))
                .fold(0u64, |sum, seg| sum.saturating_add(seg.write_cursor))
        };

        let reclaimable = standalone_reclaimable.saturating_add(seg_reclaimable);
        if !fits(index.total_bytes.saturating_sub(reclaimable)) {
            return false;
        }

        while !fits(index.total_bytes) {
            // Reap eligible dead segments (0 live keys, no surviving
            // `tombstone_deps`) first so we never evict live data unnecessarily.
            if let Some(dead_id) = index
                .segments
                .segments
                .values()
                .find(|seg| {
                    seg.live_keys.is_empty()
                        && !unclearable_segs.contains(&seg.id)
                        && !index.segments.is_busy_active(seg.id)
                        && !seg.has_live_tombstone_deps(&index.segments.segments)
                })
                .map(|seg| seg.id)
            {
                let _ = clear_segment(
                    &self.shared,
                    &mut index,
                    &mut unclearable,
                    &mut unclearable_segs,
                    dead_id,
                    None,
                );
                continue;
            }

            let oldest_standalone = index
                .entries
                .iter()
                .filter(|&(key, entry)| {
                    entry.segment.is_none()
                        && entry.last_access < older_than
                        && !unclearable.contains(key)
                })
                .min_by_key(|&(key, entry)| (entry.last_access, *key.as_bytes()))
                .map(|(&key, entry)| (key, entry.last_access));

            let oldest_segment = index
                .segments
                .segments
                .values()
                .filter(|seg| {
                    !unclearable_segs.contains(&seg.id)
                        && seg_is_eligible(&index, &unclearable, seg)
                        && !seg.has_live_tombstone_deps(&index.segments.segments)
                })
                .map(|seg| {
                    let seg_ts = seg
                        .live_keys
                        .iter()
                        .filter_map(|k| index.entries.get(k))
                        .map(|e| e.last_access)
                        .max()
                        .unwrap_or(seg.max_last_access);
                    (seg.id, seg_ts)
                })
                .min_by_key(|&(id, ts)| (ts, id));

            match (oldest_standalone, oldest_segment) {
                (Some((key, leg_ts)), Some((seg_id, seg_ts))) => {
                    if leg_ts <= seg_ts {
                        let _ = clear_key(&self.shared, &mut index, &mut unclearable, key, None);
                    } else {
                        let _ = clear_segment(
                            &self.shared,
                            &mut index,
                            &mut unclearable,
                            &mut unclearable_segs,
                            seg_id,
                            None,
                        );
                    }
                }
                (Some((key, _)), None) => {
                    let _ = clear_key(&self.shared, &mut index, &mut unclearable, key, None);
                }
                (None, Some((seg_id, _))) => {
                    let _ = clear_segment(
                        &self.shared,
                        &mut index,
                        &mut unclearable,
                        &mut unclearable_segs,
                        seg_id,
                        None,
                    );
                }
                (None, None) => break,
            }
        }

        fits(index.total_bytes)
    }

    /// Asks the volume's device to put on permanent storage what the writer
    /// handed it. A landed write survives a process death, not a power cut
    /// (`sync_payload`): an object that replaces the only other copy of its
    /// rows needs this first.
    pub fn flush_device(&self) -> bool {
        #[cfg(target_vendor = "apple")]
        if rustix::fs::fcntl_fullfsync(&self.shared.root.fd).is_ok() {
            return true;
        }
        self.shared.sync().is_ok()
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, windows))]
mod windows_tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::mpsc;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use super::super::ColdLayerBlock;
    use super::*;

    #[test]
    fn windows_set_modified_persists_ntfs_timestamp_across_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "mlx-cold-moved-win-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let fp = ColdCacheFingerprint::from_components([b"moved-win".as_slice()]);
        let layout = ColdCacheLayout {
            block_size: 16,
            num_layers: 2,
            num_kv_heads: 1,
            head_size: 8,
            cache_dtype: "Int8".to_string(),
            key_bytes_per_layer: 160,
            value_bytes_per_layer: 144,
        };
        let tokens: Vec<u32> = (0..16).collect();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &tokens, &[], 0, 0);
        let blk = ColdCacheBlock {
            key,
            fingerprint: fp,
            tokens,
            layers: (0..2u8)
                .map(|layer| ColdLayerBlock {
                    keys: vec![layer; 160],
                    values: vec![!layer; 144],
                })
                .collect(),
            layout: layout.clone(),
        };

        let manager = ColdCacheManager::open_at(dir.clone(), 1 << 30, 0, 8).unwrap();
        let (done, landed) = mpsc::channel();
        assert_eq!(
            manager.enqueue_tracked(
                blk.clone(),
                MakeRoom::Refuse,
                Instant::now() + Duration::from_secs(10),
                done,
            ),
            Ok(true)
        );
        assert!(matches!(
            landed.recv_timeout(Duration::from_secs(10)),
            Ok(Landed::Block { ok: true, .. })
        ));

        // 100ns-aligned NTFS FILETIME value.
        let source_time: u128 = 1_700_000_000 * 1_000_000_000 + 123_456_700;
        assert!(manager.set_modified(&key, source_time));
        assert_eq!(manager.modified(&key), Some(source_time));
        let disk_mtime = fs::metadata(dir.join(object_file_name(&key, ColdGroup::Kv)))
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        assert_eq!(disk_mtime, source_time);
        assert!(manager.flush_device());
        assert!(manager.close(Duration::from_secs(10)));

        let reopened = ColdCacheManager::open_at(dir, manager.total_bytes(), 0, 8).unwrap();
        assert_eq!(reopened.modified(&key), Some(source_time));
        assert_eq!(reopened.read_back(key, fp, &layout), Some(blk));
    }
}
