//! Read-only access to a cache directory another load wrote. Unlike
//! [`ColdCacheManager`](super::ColdCacheManager) it keeps no index, removes
//! no writer temp file, prunes no damaged or foreign object and touches no
//! file's time: the directory is byte-for-byte the same after any read.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Mutex;

use sha2::Digest;

use super::aligned_io;
use super::segment;
use super::{
    ColdCacheBlock, ColdCacheFingerprint, ColdCacheKey, ColdCacheLayout, ColdGroup, ColdStateLabel,
    ColdStateLayout, FileIdentity, RootDir, STATE_LABEL_HEADER_CAP, decode_block,
    decode_segment_record, entry_gone, header_overhead, hex_encode, now_tick, object_file_name,
    open_identity, parse_object_name, read_state_header, state_checksum_prefix, sync_payload,
};

/// One canonical object of a source directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdSourceEntry {
    pub key: ColdCacheKey,
    pub group: ColdGroup,
    pub bytes: u64,
    /// Modification time, nanoseconds since the Unix epoch.
    pub modified: u128,
}

#[derive(Clone, Debug)]
pub(super) struct SourceSegmentRecord {
    pub file_name: String,
    pub seg_id: u64,
    pub offset: u64,
    pub payload_len: u64,
    pub slot_bytes: u64,
    pub modified: u128,
}

#[derive(Default)]
struct SourceSegmentInfo {
    file_name: String,
    identity: Option<FileIdentity>,
    scanned_len: u64,
    live_keys: HashSet<ColdCacheKey>,
    tombstone_deps: HashSet<u64>,
    /// Keys whose durable tombstones live in this segment (used to keep the
    /// tombstone segment alive while any standalone legacy `<key>.safetensors`
    /// file for one of those keys still exists on disk).
    tombstone_keys: HashSet<ColdCacheKey>,
    /// Exclusively locked file handle when this segment is a private tombstone
    /// segment created by `ColdSourceReader::remove_moved` for partial moves.
    owned_tombstone_file: Option<File>,
}

impl Drop for SourceSegmentInfo {
    fn drop(&mut self) {
        if let Some(file) = self.owned_tombstone_file.take() {
            aligned_io::unlock_segment(&file);
        }
    }
}

#[derive(Default)]
struct SourceSegments {
    live_kv: HashMap<ColdCacheKey, SourceSegmentRecord>,
    suppressed_kv: HashMap<ColdCacheKey, u128>,
    segments: HashMap<u64, SourceSegmentInfo>,
    data_segs_by_key: HashMap<ColdCacheKey, HashSet<u64>>,
    max_data_ts_by_key: HashMap<ColdCacheKey, u128>,
    removed_kv: HashSet<ColdCacheKey>,
    max_seg_id: u64,
    tomb_seg_id: Option<u64>,
    nonce: u64,
}

pub(super) enum SourceKvLookup {
    Segment(SourceSegmentRecord),
    Absent,
    PerObject,
}

/// A cache directory opened for reading only.
pub struct ColdSourceReader {
    root: RootDir,
    segments: Mutex<SourceSegments>,
}

impl ColdSourceReader {
    /// Opens `dir`, which must exist, be a directory (not a symlink) and be
    /// owned by this user; nothing is created.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let root = open_read_only(dir)?;
        let segments = scan_source_segments(&root)?;
        Ok(Self {
            root,
            segments: Mutex::new(segments),
        })
    }

    pub fn path(&self) -> &Path {
        &self.root.path
    }

    /// Every canonical object (per-object files and live `.coldseg` KV
    /// records), ordered by canonical name; writer temps and foreign files
    /// are left out and left alone.
    pub fn entries(&self) -> Result<Vec<ColdSourceEntry>, String> {
        let segs = self
            .segments
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let names = self.root.entry_names()?;
        let mut out: Vec<(String, ColdSourceEntry)> = Vec::new();
        for name in &names {
            let Some((key, group)) = parse_object_name(name) else {
                continue;
            };
            let Some((bytes, modified)) = self.root.stat_file(name) else {
                continue;
            };
            if group == ColdGroup::Kv {
                if segs.live_kv.contains_key(&key) || segs.removed_kv.contains(&key) {
                    continue;
                }
                if segs
                    .suppressed_kv
                    .get(&key)
                    .is_some_and(|&tomb_ts| tomb_ts >= modified)
                {
                    continue;
                }
            }
            out.push((
                name.clone(),
                ColdSourceEntry {
                    key,
                    group,
                    bytes,
                    modified,
                },
            ));
        }
        for (&key, rec) in &segs.live_kv {
            out.push((
                object_file_name(&key, ColdGroup::Kv),
                ColdSourceEntry {
                    key,
                    group: ColdGroup::Kv,
                    bytes: rec.slot_bytes,
                    modified: rec.modified,
                },
            ));
        }
        out.sort_by(|(a, _), (b, _)| a.cmp(b));
        Ok(out.into_iter().map(|(_, entry)| entry).collect())
    }

    pub(super) fn lookup_kv(&self, key: &ColdCacheKey) -> SourceKvLookup {
        let segs = self
            .segments
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(rec) = segs.live_kv.get(key) {
            return SourceKvLookup::Segment(rec.clone());
        }
        if segs.removed_kv.contains(key) {
            return SourceKvLookup::Absent;
        }
        if let Some(&tomb_ts) = segs.suppressed_kv.get(key) {
            let legacy_name = object_file_name(key, ColdGroup::Kv);
            if self
                .root
                .stat_file(&legacy_name)
                .is_none_or(|(_, modified)| tomb_ts >= modified)
            {
                return SourceKvLookup::Absent;
            }
        }
        SourceKvLookup::PerObject
    }

    pub(super) fn remove_moved_kv(&self, key: ColdCacheKey) -> Option<bool> {
        let mut segs = self
            .segments
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let legacy_name = object_file_name(&key, ColdGroup::Kv);
        let Some(rec) = segs.live_kv.get(&key).cloned() else {
            if segs.removed_kv.contains(&key) {
                return Some(true);
            }
            // Winning copy was a per-object `<key>.safetensors` file, but one
            // or more older records for `key` still exist in surviving `.coldseg`
            // segments: persist a durable tombstone BEFORE unlinking the
            // per-object file so reopening cannot resurrect an older segment copy.
            let has_surviving_seg_copy = segs
                .data_segs_by_key
                .get(&key)
                .is_some_and(|set| set.iter().any(|id| segs.segments.contains_key(id)));
            if !has_surviving_seg_copy {
                return None;
            }
            let legacy_ts = self.root.stat_file(&legacy_name).map_or(0, |(_, ts)| ts);
            let max_seg_ts = segs.max_data_ts_by_key.get(&key).copied().unwrap_or(0);
            let deleted_at = now_tick().max(legacy_ts.max(max_seg_ts).saturating_add(1));
            if !persist_source_tombstone(&self.root, &mut segs, key, deleted_at) {
                return Some(false);
            }
            if !entry_gone(self.root.unlink(&legacy_name)) {
                return Some(false);
            }
            segs.removed_kv.insert(key);
            segs.suppressed_kv.insert(key, deleted_at);
            reap_dead_source_segments(&self.root, &mut segs);
            return Some(true);
        };

        // Check whether removing `key` makes its containing segment immediately
        // dead (zero other live keys and zero surviving `tombstone_deps`), AND
        // whether any OTHER surviving segment still holds an older shadowed copy
        // of `key` that would resurrect on reopen without a durable tombstone.
        let seg_would_be_dead = segs.segments.get(&rec.seg_id).is_some_and(|info| {
            info.live_keys.len() == 1
                && info.live_keys.contains(&key)
                && !info
                    .tombstone_deps
                    .iter()
                    .any(|dep| *dep != rec.seg_id && segs.segments.contains_key(dep))
                && !info.tombstone_keys.iter().any(|k| {
                    self.root
                        .stat_file(&object_file_name(k, ColdGroup::Kv))
                        .is_some()
                })
        });
        let has_other_data_seg = segs.data_segs_by_key.get(&key).is_some_and(|set| {
            set.iter()
                .any(|&id| id != rec.seg_id && segs.segments.contains_key(&id))
        });

        if seg_would_be_dead && !has_other_data_seg {
            // Clear any shadowed legacy per-object file first, then verify &
            // unlink the segment BEFORE mutating in-memory state so a failed
            // unlink, an active external writer lock, or an unseen concurrent
            // append returns `false` and retries cleanly on the next call.
            if !entry_gone(self.root.unlink(&legacy_name)) {
                return Some(false);
            }
            let unlinked = segs
                .segments
                .get_mut(&rec.seg_id)
                .is_some_and(|info| try_unlink_verified_source_segment(&self.root, info));
            if !unlinked {
                return Some(false);
            }
            segs.live_kv.remove(&key);
            segs.removed_kv.insert(key);
            remove_source_segment_record(&mut segs, rec.seg_id);
            reap_dead_source_segments(&self.root, &mut segs);
            return Some(true);
        }

        // Sibling live keys, surviving `tombstone_deps`, or an older shadowed
        // copy in another surviving segment keep `key` reachable on reopen:
        // persist a durable tombstone in a source-reader-owned segment first.
        let max_seg_ts = segs.max_data_ts_by_key.get(&key).copied().unwrap_or(0);
        let deleted_at = now_tick().max(rec.modified.max(max_seg_ts).saturating_add(1));
        if !persist_source_tombstone(&self.root, &mut segs, key, deleted_at) {
            return Some(false);
        }
        if !entry_gone(self.root.unlink(&legacy_name)) {
            return Some(false);
        }
        segs.live_kv.remove(&key);
        segs.removed_kv.insert(key);
        segs.suppressed_kv.insert(key, deleted_at);
        if let Some(info) = segs.segments.get_mut(&rec.seg_id) {
            info.live_keys.remove(&key);
        }
        reap_dead_source_segments(&self.root, &mut segs);
        Some(true)
    }

    /// The layout and label of the state object for `key` from its header
    /// alone; the file's size must be exactly header + spans.
    pub fn state_label(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
    ) -> Option<(ColdStateLayout, ColdStateLabel)> {
        self.read_object(key, ColdGroup::DFlash2State, |file| {
            let header = read_state_header(file, key, fingerprint, STATE_LABEL_HEADER_CAP).ok()?;
            let expected = header
                .layout
                .payload_bytes()?
                .checked_add(header.header_len)?;
            (file.metadata().ok()?.len() == expected).then_some((header.layout, header.label))
        })
    }

    /// The state object for `key`, its payload read into `into` and checked
    /// against the header's checksum. On `None` the contents of `into` are
    /// unspecified.
    pub fn read_state(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        into: &mut Vec<u8>,
    ) -> Option<(ColdStateLayout, ColdStateLabel)> {
        self.read_object(key, ColdGroup::DFlash2State, |file| {
            let header = read_state_header(file, key, fingerprint, STATE_LABEL_HEADER_CAP).ok()?;
            let payload = header.layout.payload_bytes()?;
            if file.metadata().ok()?.len() != payload.checked_add(header.header_len)? {
                return None;
            }
            into.clear();
            into.resize(usize::try_from(payload).ok()?, 0);
            let mut tail = [0u8; 1];
            if file.read_exact(into).is_err() || !matches!(file.read(&mut tail), Ok(0)) {
                return None;
            }
            let mut hasher = state_checksum_prefix(&header.layout, &header.label);
            hasher.update(&*into);
            (hex_encode(&hasher.finalize()) == header.checksum)
                .then_some((header.layout, header.label))
        })
    }

    /// The KV block for `key`, decoded and checked as a restore checks it;
    /// `None` unless its layout is exactly `expected`.
    pub fn read_block(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        expected: &ColdCacheLayout,
    ) -> Option<ColdCacheBlock> {
        let bound = block_bound(expected)?;
        match self.lookup_kv(&key) {
            SourceKvLookup::Segment(rec) => {
                if rec.payload_len > bound {
                    return None;
                }
                let slot_usize = usize::try_from(rec.slot_bytes).ok()?;
                let file = self.root.open_existing(&rec.file_name).ok()?;
                let mut buf = aligned_io::AlignedIoBuf::new(slot_usize).ok()?;
                aligned_io::pread_exact(&file, rec.offset, &mut buf.as_mut_slice()[..slot_usize])
                    .ok()?;
                decode_segment_record(
                    &buf.as_slice()[..slot_usize],
                    key,
                    fingerprint,
                    rec.payload_len,
                    rec.slot_bytes,
                )
                .ok()
                .filter(|block| block.layout == *expected)
            }
            SourceKvLookup::Absent => None,
            SourceKvLookup::PerObject => self.read_object(key, ColdGroup::Kv, |file| {
                let bytes = aligned_io::read_bounded_aligned(file, bound, || Ok(())).ok()??;
                decode_block(&bytes, key, fingerprint)
                    .ok()
                    .filter(|block| block.layout == *expected)
            }),
        }
    }

    fn read_object<T>(
        &self,
        key: ColdCacheKey,
        group: ColdGroup,
        read: impl FnOnce(&mut File) -> Option<T>,
    ) -> Option<T> {
        let name = object_file_name(&key, group);
        let mut file = self.root.open_existing(&name).ok()?;
        read(&mut file)
    }

    pub(super) fn root(&self) -> &RootDir {
        &self.root
    }
}

/// Read-only causal scan of `.coldseg` segment files in `root`. Never creates,
/// modifies, touches, or unlinks any file.
fn scan_source_segments(root: &RootDir) -> Result<SourceSegments, String> {
    let names = root.entry_names()?;
    let mut segment_files: Vec<(u64, String)> = Vec::new();
    let mut legacy_kv_ts: HashMap<ColdCacheKey, u128> = HashMap::new();
    for name in &names {
        if let Some(seg_id) = segment::parse_segment_file_name(name) {
            segment_files.push((seg_id, name.clone()));
            continue;
        }
        if let Some((key, ColdGroup::Kv)) = parse_object_name(name)
            && let Some((_, modified)) = root.stat_file(name)
        {
            legacy_kv_ts.insert(key, modified);
        }
    }
    if segment_files.is_empty() {
        return Ok(SourceSegments::default());
    }

    segment_files.sort_by_key(|(id, _)| *id);
    let mut out = SourceSegments::default();
    let mut events: Vec<(u128, u64, u64, String, segment::RecoveredRecord)> = Vec::new();
    for (seg_id, name) in segment_files {
        out.max_seg_id = out.max_seg_id.max(seg_id);
        let Ok(file) = root.open_existing(&name) else {
            continue;
        };
        let Ok(meta) = file.metadata() else {
            continue;
        };
        let file_len = meta.len();
        let identity = open_identity(&file);
        let Some((_, _, records)) = segment::scan_segment_for_recovery(&file, seg_id, file_len)
        else {
            continue;
        };
        if records.is_empty() {
            continue;
        }
        out.segments.insert(
            seg_id,
            SourceSegmentInfo {
                file_name: name.clone(),
                identity,
                scanned_len: file_len,
                live_keys: HashSet::new(),
                tombstone_deps: HashSet::new(),
                tombstone_keys: HashSet::new(),
                owned_tombstone_file: None,
            },
        );
        for rec in records {
            events.push((rec.last_access, seg_id, rec.offset, name.clone(), rec));
        }
    }

    let mut latest_ts = legacy_kv_ts;
    let mut seen_data_segs: HashMap<ColdCacheKey, HashSet<u64>> = HashMap::new();
    events.sort_by_key(|(ts, seg_id, offset, _, _)| (*ts, *seg_id, *offset));
    for (ts, seg_id, _offset, name, rec) in events {
        if !rec.is_tombstone {
            out.data_segs_by_key
                .entry(rec.key)
                .or_default()
                .insert(seg_id);
            out.max_data_ts_by_key
                .entry(rec.key)
                .and_modify(|prev| *prev = (*prev).max(rec.last_access))
                .or_insert(rec.last_access);
            seen_data_segs.entry(rec.key).or_default().insert(seg_id);
        } else if let Some(tomb_seg) = out.segments.get_mut(&seg_id) {
            tomb_seg.tombstone_keys.insert(rec.key);
            if let Some(holder_segs) = seen_data_segs.get(&rec.key) {
                for &dep_id in holder_segs {
                    if dep_id != seg_id {
                        tomb_seg.tombstone_deps.insert(dep_id);
                    }
                }
            }
        }
        if latest_ts.get(&rec.key).is_some_and(|&prev| ts < prev) {
            continue;
        }
        latest_ts.insert(rec.key, ts);
        if rec.is_tombstone {
            if let Some(old) = out.live_kv.remove(&rec.key)
                && let Some(old_seg) = out.segments.get_mut(&old.seg_id)
            {
                old_seg.live_keys.remove(&rec.key);
            }
            out.suppressed_kv.insert(rec.key, ts);
        } else {
            out.suppressed_kv.remove(&rec.key);
            if let Some(old) = out.live_kv.insert(
                rec.key,
                SourceSegmentRecord {
                    file_name: name,
                    seg_id,
                    offset: rec.offset,
                    payload_len: rec.payload_len,
                    slot_bytes: rec.slot_bytes,
                    modified: rec.last_access,
                },
            ) && old.seg_id != seg_id
                && let Some(old_seg) = out.segments.get_mut(&old.seg_id)
            {
                old_seg.live_keys.remove(&rec.key);
            }
            if let Some(seg) = out.segments.get_mut(&seg_id) {
                seg.live_keys.insert(rec.key);
            }
        }
    }
    Ok(out)
}

fn remove_source_segment_record(segs: &mut SourceSegments, removed_seg_id: u64) {
    if segs.tomb_seg_id == Some(removed_seg_id) {
        segs.tomb_seg_id = None;
    }
    if let Some(mut info) = segs.segments.remove(&removed_seg_id)
        && let Some(file) = info.owned_tombstone_file.take()
    {
        aligned_io::unlock_segment(&file);
    }
    for info in segs.segments.values_mut() {
        info.tombstone_deps.remove(&removed_seg_id);
    }
    segs.data_segs_by_key.retain(|_, set| {
        set.remove(&removed_seg_id);
        !set.is_empty()
    });
}

/// Verify that a `.coldseg` file has NOT been locked by an active writer,
/// replaced by another inode, or appended to since `ColdSourceReader::open`
/// scanned it, and unlink it atomically while holding the exclusive lock.
fn try_unlink_verified_source_segment(root: &RootDir, info: &mut SourceSegmentInfo) -> bool {
    if let Some(owned) = info.owned_tombstone_file.as_ref() {
        let same_path = open_identity(owned).is_none_or(|open_id| {
            root.stat_identity(&info.file_name)
                .is_some_and(|(path_id, _)| path_id == open_id)
        });
        let same_len = owned
            .metadata()
            .ok()
            .is_some_and(|meta| meta.len() == info.scanned_len);
        if !same_path || !same_len {
            return false;
        }
        let unlinked = entry_gone(root.unlink(&info.file_name));
        if unlinked && let Some(file) = info.owned_tombstone_file.take() {
            aligned_io::unlock_segment(&file);
        }
        return unlinked;
    }

    let file = match root.open_existing(&info.file_name) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return true,
        Err(_) => return false,
    };
    if !aligned_io::try_lock_segment_exclusive(&file) {
        return false;
    }
    let open_id = open_identity(&file);
    let identity_ok = info
        .identity
        .is_none_or(|scanned_id| open_id == Some(scanned_id))
        && open_id.is_none_or(|id| {
            root.stat_identity(&info.file_name)
                .is_some_and(|(path_id, _)| path_id == id)
        });
    let len_ok = file
        .metadata()
        .ok()
        .is_some_and(|meta| meta.len() == info.scanned_len);
    let unlinked = if identity_ok && len_ok {
        entry_gone(root.unlink(&info.file_name))
    } else {
        false
    };
    aligned_io::unlock_segment(&file);
    unlinked
}

fn reap_dead_source_segments(root: &RootDir, segs: &mut SourceSegments) {
    let mut failed_unlink: HashSet<u64> = HashSet::new();
    loop {
        let next_dead = segs
            .segments
            .iter()
            .find(|(id, info)| {
                let id = **id;
                info.live_keys.is_empty()
                    && !failed_unlink.contains(&id)
                    && !info
                        .tombstone_deps
                        .iter()
                        .any(|dep| *dep != id && segs.segments.contains_key(dep))
                    && !info.tombstone_keys.iter().any(|k| {
                        root.stat_file(&object_file_name(k, ColdGroup::Kv))
                            .is_some()
                    })
            })
            .map(|(&id, _)| id);
        let Some(dead_id) = next_dead else {
            break;
        };
        let unlinked = segs
            .segments
            .get_mut(&dead_id)
            .is_some_and(|info| try_unlink_verified_source_segment(root, info));
        if unlinked {
            remove_source_segment_record(segs, dead_id);
        } else {
            failed_unlink.insert(dead_id);
        }
    }
}

fn allocate_source_tomb_seg_id(segs: &mut SourceSegments, created_ns: u128) -> u64 {
    segs.nonce = segs.nonce.wrapping_add(1);
    let ms = ((created_ns / 1_000_000) as u64) & 0x0FFF_FFFF_FFFF;
    let mut z = ((std::process::id() as u64) << 32)
        ^ (created_ns as u64)
        ^ segs.nonce.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let mut id = (ms << 20) | (z & 0xF_FFFF);
    if id == 0 || id <= segs.max_seg_id {
        id = segs.max_seg_id.saturating_add(1);
    }
    while segs.segments.contains_key(&id) {
        id = id.saturating_add(1);
    }
    segs.max_seg_id = id;
    id
}

/// Persist a durable v1 tombstone record in a private exclusively-locked
/// `.coldseg` file so partially moved KV keys stay absent if the source
/// directory is reopened before sibling keys in the original segment move.
fn persist_source_tombstone(
    root: &RootDir,
    segs: &mut SourceSegments,
    key: ColdCacheKey,
    deleted_at: u128,
) -> bool {
    let Ok(tomb_buf) = segment::encode_tombstone_aligned(key, deleted_at) else {
        return false;
    };
    let deps: Vec<u64> = segs
        .data_segs_by_key
        .get(&key)
        .map(|set| {
            set.iter()
                .copied()
                .filter(|id| segs.segments.contains_key(id))
                .collect()
        })
        .unwrap_or_default();

    // Fast path: append to our already-locked private tombstone segment.
    if let Some(tid) = segs.tomb_seg_id
        && let Some(info) = segs.segments.get_mut(&tid)
        && let Some(file) = info.owned_tombstone_file.as_ref()
    {
        let still_linked = aligned_io::file_is_still_linked(file)
            && open_identity(file).is_none_or(|open_id| {
                root.stat_identity(&info.file_name)
                    .is_some_and(|(path_id, _)| path_id == open_id)
            });
        if still_linked {
            let offset = info.scanned_len;
            if aligned_io::pwrite_all(file, offset, tomb_buf.as_slice()).is_ok()
                && sync_payload(file).is_ok()
            {
                aligned_io::fadvise_dontneed(file, offset, segment::TOMBSTONE_SLOT_BYTES);
                info.scanned_len = offset.saturating_add(segment::TOMBSTONE_SLOT_BYTES);
                info.tombstone_keys.insert(key);
                for dep in deps {
                    if dep != tid {
                        info.tombstone_deps.insert(dep);
                    }
                }
                return true;
            }
            let _ = file.set_len(offset);
            return false;
        }
        if let Some(old_file) = info.owned_tombstone_file.take() {
            aligned_io::unlock_segment(&old_file);
        }
        segs.tomb_seg_id = None;
    }

    // Slow path: stage and atomically publish a brand-new private tombstone segment.
    for _ in 0..8 {
        let tid = allocate_source_tomb_seg_id(segs, deleted_at);
        let final_name = segment::segment_file_name(tid);
        let temp_name = segment::segment_temp_file_name(tid, std::process::id(), segs.nonce);
        let Ok(page0) = segment::encode_segment_header(tid, deleted_at) else {
            return false;
        };
        let Ok(file) = root.create_segment_exclusive(&temp_name) else {
            return false;
        };
        let locked = aligned_io::try_lock_segment_exclusive(&file);
        if !locked {
            drop(file);
            let _ = root.unlink(&temp_name);
            return false;
        }
        let slices = [page0.as_slice(), tomb_buf.as_slice()];
        if aligned_io::pwritev_all(&file, 0, &slices).is_err() || sync_payload(&file).is_err() {
            aligned_io::unlock_segment(&file);
            drop(file);
            let _ = root.unlink(&temp_name);
            return false;
        }
        match root.link_noclobber(&temp_name, &final_name) {
            Ok(()) => {
                let _ = root.unlink(&temp_name);
                if root.sync().is_err() {
                    aligned_io::unlock_segment(&file);
                    drop(file);
                    let _ = root.unlink(&final_name);
                    return false;
                }
                let total_len =
                    segment::SEGMENT_HEADER_BYTES.saturating_add(segment::TOMBSTONE_SLOT_BYTES);
                aligned_io::fadvise_dontneed(&file, 0, total_len);
                let identity = open_identity(&file);
                let mut tombstone_deps = HashSet::new();
                for dep in deps {
                    if dep != tid {
                        tombstone_deps.insert(dep);
                    }
                }
                segs.segments.insert(
                    tid,
                    SourceSegmentInfo {
                        file_name: final_name,
                        identity,
                        scanned_len: total_len,
                        live_keys: HashSet::new(),
                        tombstone_deps,
                        tombstone_keys: HashSet::from([key]),
                        owned_tombstone_file: Some(file),
                    },
                );
                segs.tomb_seg_id = Some(tid);
                return true;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                aligned_io::unlock_segment(&file);
                drop(file);
                let _ = root.unlink(&temp_name);
                continue;
            }
            Err(_) => {
                aligned_io::unlock_segment(&file);
                drop(file);
                let _ = root.unlink(&temp_name);
                return false;
            }
        }
    }
    false
}

/// The encoded size of a block of `layout` (`ColdCacheBlock::encoded_len`).
pub(super) fn block_bound(layout: &ColdCacheLayout) -> Option<u64> {
    let layer =
        (layout.key_bytes_per_layer as u64).checked_add(layout.value_bytes_per_layer as u64)?;
    layer
        .checked_mul(u64::from(layout.num_layers))?
        .checked_add(u64::from(layout.block_size).checked_mul(4)?)?
        .checked_add(header_overhead(u64::from(layout.num_layers)))
}

#[cfg(unix)]
fn open_read_only(dir: &Path) -> Result<RootDir, String> {
    use rustix::fs::{Mode, OFlags, fstat, open};
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let fd = open(dir, flags, Mode::empty())
        .map_err(|e| format!("open cold-cache source {}: {e}", dir.display()))?;
    let stat = fstat(&fd).map_err(|e| format!("stat cold-cache source: {e}"))?;
    // SAFETY: geteuid has no preconditions and cannot fail.
    if stat.st_uid != unsafe { libc::geteuid() } {
        return Err("cold-cache source is not owned by the current user".to_string());
    }
    Ok(RootDir {
        path: dir.to_path_buf(),
        fd,
    })
}

#[cfg(windows)]
fn open_read_only(dir: &Path) -> Result<RootDir, String> {
    use crate::win_security::{OwnerCheck, check_dir_owner, is_plain_dir};
    let meta = std::fs::symlink_metadata(dir)
        .map_err(|e| format!("open cold-cache source {}: {e}", dir.display()))?;
    if !is_plain_dir(&meta) {
        return Err(format!(
            "cold-cache source {} is not a plain directory",
            dir.display()
        ));
    }
    match check_dir_owner(dir, &meta) {
        OwnerCheck::Mine => Ok(RootDir {
            path: dir.to_path_buf(),
        }),
        OwnerCheck::NotFound => Err(format!(
            "open cold-cache source {}: not found",
            dir.display()
        )),
        OwnerCheck::AccessDenied | OwnerCheck::Other => {
            Err("cold-cache source is not owned by the current user".to_string())
        }
    }
}

#[cfg(all(not(unix), not(windows)))]
fn open_read_only(dir: &Path) -> Result<RootDir, String> {
    match std::fs::symlink_metadata(dir) {
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => Ok(RootDir {
            path: dir.to_path_buf(),
        }),
        _ => Err(format!(
            "cold-cache source {} is not a plain directory",
            dir.display()
        )),
    }
}

#[cfg(test)]
mod tests;
