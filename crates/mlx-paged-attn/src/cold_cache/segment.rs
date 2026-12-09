//! Append-only, 16 KiB-aligned, `F_NOCACHE` cold KV segment format and table.
//!
//! Layout of each `seg-{seg_id:016x}.coldseg` file:
//! - Page 0 (`[0..16384)`): `MLXCSEG1` header + SHA-256 prefix digest + zero pad.
//! - Records starting at offset `16384`, each starting on a 16 KiB boundary and
//!   spanning `slot_bytes = (128 + payload_len).next_multiple_of(16384)`:
//!   - `[0..128)`: `MLXCREC1` record header (key, fingerprint, lengths, access
//!     timestamp, header digest, payload digest).
//!   - `[128..128 + payload_len)`: exact `encode_block` SafeTensors bytes.
//!   - `[128 + payload_len..slot_bytes)`: zero padding.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use super::aligned_io::{
    AlignedIoBuf, IO_ALIGN, pread_exact, pread_up_to, try_lock_segment_exclusive, unlock_segment,
};
use super::{ColdCacheFingerprint, ColdCacheKey};

/// Default preallocated target size per cold KV segment (256 MiB).
pub const DEFAULT_SEGMENT_BYTES: u64 = 256 * 1024 * 1024;
/// Minimum valid segment size (64 KiB, allows small test segments).
pub const MIN_SEGMENT_BYTES: u64 = 64 * 1024;
/// Maximum KV blocks coalesced into a single `pwritev` + `fsync` batch.
pub(super) const MAX_SEGMENT_WRITE_BATCH: usize = 16;
/// Maximum aligned bytes coalesced into a single `pwritev` batch (16 MiB).
pub(super) const MAX_SEGMENT_BATCH_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum contiguous byte run coalesced into a single `preadv` restore call.
pub(super) const MAX_RESTORE_COALESCE_BYTES: u64 = 4 * 1024 * 1024;

pub(super) const SEGMENT_HEADER_BYTES: u64 = IO_ALIGN as u64;
pub(super) const RECORD_HEADER_BYTES: usize = 128;
pub(super) const TOMBSTONE_SLOT_BYTES: u64 = IO_ALIGN as u64;

pub(super) const REC_FLAG_DATA: u32 = 0;
pub(super) const REC_FLAG_TOMBSTONE: u32 = 1;

const SEG_MAGIC: &[u8; 8] = b"MLXCSEG1";
const REC_MAGIC: &[u8; 8] = b"MLXCREC1";
const SEG_VERSION: u32 = 1;
const SEG_PREFIX: &str = "seg-";
const SEG_SUFFIX: &str = ".coldseg";
const SEG_TEMP_PREFIX: &str = ".seg-";
const SEG_TEMP_SUFFIX: &str = ".tmp";

/// Storage mode for KV blocks inside [`super::ColdCacheManager`].
///
/// Non-KV objects (`DFlash2State`, sidecars) always keep their atomic per-object
/// files (with Layer 1 `F_NOCACHE` + aligned I/O) so `relabel_state` and
/// `FileIdentity` contracts remain unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColdStorageMode {
    /// One `<64-hex>.safetensors` file per KV block (legacy/test default for `open_at`).
    PerObject,
    /// Coalesced preallocated `F_NOCACHE` append-only `.coldseg` segment files
    /// with batched `pwritev` + single `fsync` and coalesced `preadv` restores.
    Segmented {
        /// Target rotation size per segment in bytes (clamped to `>= 64 KiB`).
        segment_bytes: u64,
    },
}

impl ColdStorageMode {
    /// Default mode for [`super::ColdCacheManager::open_default`] /
    /// [`super::ColdCacheManager::open_default_at`] and `DiskTier`: `Segmented`
    /// with 256 MiB segments, overridable via `MLX_COLD_CACHE_MODE=per_object`
    /// and `MLX_COLD_CACHE_SEGMENT_BYTES=<bytes>`.
    pub fn from_env_default() -> Self {
        if let Ok(mode) = std::env::var("MLX_COLD_CACHE_MODE") {
            let trimmed = mode.trim();
            if trimmed.eq_ignore_ascii_case("per_object")
                || trimmed.eq_ignore_ascii_case("per-object")
                || trimmed.eq_ignore_ascii_case("legacy")
            {
                return Self::PerObject;
            }
        }
        let segment_bytes = std::env::var("MLX_COLD_CACHE_SEGMENT_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|v| v.max(MIN_SEGMENT_BYTES))
            .unwrap_or(DEFAULT_SEGMENT_BYTES);
        Self::Segmented { segment_bytes }
    }
}

/// On-disk location of a KV block stored inside a `.coldseg` segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SegmentLocation {
    pub seg_id: u64,
    pub offset: u64,
    pub payload_len: u64,
    pub slot_bytes: u64,
}

/// In-memory metadata for one `.coldseg` segment file. Owned inside
/// `CacheIndex` under `shared.index` so there are zero extra lock levels.
pub(super) struct SegmentMeta {
    pub id: u64,
    pub file_name: String,
    pub file: Arc<File>,
    /// Committed disk size of this segment (exact multiple of `IO_ALIGN`).
    pub write_cursor: u64,
    pub sealed: bool,
    /// True when this manager currently holds the per-open-file-description
    /// exclusive lock (`flock` / `LockFileEx`) on `self.file`. Tracked
    /// explicitly because Windows `LockFileEx` is NOT re-entrant on the same
    /// handle.
    pub holds_lock: bool,
    pub max_last_access: u128,
    pub live_keys: HashSet<ColdCacheKey>,
    /// Older segment IDs whose on-disk data records are suppressed by tombstones
    /// persisted in this segment. This segment must not be reclaimed until every
    /// ID in `tombstone_deps` is no longer present in `SegmentTable::segments`.
    pub tombstone_deps: HashSet<u64>,
    /// Exact highest on-disk tombstone timestamp per key persisted in this
    /// segment (never advanced by in-memory read `touch_segment` LRU updates).
    /// Used when compacting a tombstone cycle so carried-forward tombstones
    /// preserve each deletion's original causal timestamp.
    pub tombstone_ts: HashMap<ColdCacheKey, u128>,
    /// Keys that have more than one on-disk data record within this segment
    /// (same-segment overwrite), used by `set_modified` to reject backdating a
    /// live record below an earlier surviving duplicate in the same segment.
    pub duplicate_data_keys: HashSet<ColdCacheKey>,
}

impl SegmentMeta {
    pub(super) fn record_tombstone(&mut self, key: ColdCacheKey, ts: u128) {
        self.tombstone_ts
            .entry(key)
            .and_modify(|prev| {
                if ts > *prev {
                    *prev = ts;
                }
            })
            .or_insert(ts);
    }
    pub(super) fn has_live_tombstone_deps(&self, segments: &BTreeMap<u64, SegmentMeta>) -> bool {
        self.tombstone_deps
            .iter()
            .any(|dep| *dep != self.id && segments.contains_key(dep))
    }

    /// Acquire the non-blocking exclusive per-open-file-description lock on
    /// `self.file`, returning `true` immediately when this manager already
    /// holds it (safe on both Unix `flock` and non-reentrant Windows
    /// `LockFileEx`).
    pub(super) fn try_acquire_exclusive_lock(&mut self) -> bool {
        if self.holds_lock {
            return true;
        }
        if try_lock_segment_exclusive(&self.file) {
            self.holds_lock = true;
            true
        } else {
            false
        }
    }

    /// Release the exclusive lock on `self.file` if held by this manager.
    pub(super) fn release_exclusive_lock(&mut self) {
        if self.holds_lock {
            unlock_segment(&self.file);
            self.holds_lock = false;
        }
    }

    /// Seal this segment and release its exclusive active-writer lock so
    /// other managers/processes may safely evict it when LRU requires.
    pub(super) fn seal(&mut self) {
        self.sealed = true;
        self.release_exclusive_lock();
    }
}

/// Table of all open `.coldseg` segments in a cache directory.
#[derive(Default)]
pub(super) struct SegmentTable {
    pub segments: BTreeMap<u64, SegmentMeta>,
    pub active_seg_id: Option<u64>,
    /// True while the writer thread has an uncommitted `pwritev`+`fsync` in
    /// flight on `active_seg_id` outside the `index` lock.
    pub active_seg_busy: bool,
    pub last_seg_id: u64,
    nonce_counter: u64,
    /// Exact set of surviving segment IDs that contain an on-disk data record
    /// for each key (including older superseded copies). Used to compute exact
    /// `tombstone_deps` without falsely pinning tombstones to unrelated segments.
    pub data_segs_by_key: HashMap<ColdCacheKey, HashSet<u64>>,
}

impl SegmentTable {
    /// Allocate a strictly monotonic, cross-process collision-resistant 64-bit
    /// segment ID: high 44 bits = Unix milliseconds, low 20 bits = mixed
    /// process/timestamp/counter entropy.
    pub(super) fn allocate_unique_seg_id(&mut self, created_ns: u128) -> u64 {
        self.nonce_counter = self.nonce_counter.wrapping_add(1);
        let ms = ((created_ns / 1_000_000) as u64) & 0x0FFF_FFFF_FFFF;
        // SplitMix64 avalanche over PID, sub-ms nanoseconds, and counter.
        let mut z = ((std::process::id() as u64) << 32)
            ^ (created_ns as u64)
            ^ self.nonce_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let mut id = (ms << 20) | (z & 0xF_FFFF);
        if id == 0 || id <= self.last_seg_id {
            id = self.last_seg_id.saturating_add(1);
        }
        while self.segments.contains_key(&id) {
            id = id.saturating_add(1);
        }
        self.last_seg_id = id;
        id
    }

    pub(super) fn next_temp_nonce(&mut self) -> u64 {
        self.nonce_counter = self.nonce_counter.wrapping_add(1);
        self.nonce_counter
    }

    pub(super) fn is_busy_active(&self, seg_id: u64) -> bool {
        self.active_seg_busy && self.active_seg_id == Some(seg_id)
    }

    pub(super) fn record_data_key(&mut self, seg_id: u64, key: ColdCacheKey) {
        let inserted = self.data_segs_by_key.entry(key).or_default().insert(seg_id);
        if !inserted && let Some(seg) = self.segments.get_mut(&seg_id) {
            seg.duplicate_data_keys.insert(key);
        }
    }

    /// Returns `true` if any surviving on-disk data record for `key` exists
    /// besides the single live record in `live_seg_id` (either an older copy
    /// in another surviving segment or a superseded copy earlier in
    /// `live_seg_id` itself).
    pub(super) fn has_earlier_data_record(&self, key: &ColdCacheKey, live_seg_id: u64) -> bool {
        if self
            .segments
            .get(&live_seg_id)
            .is_some_and(|seg| seg.duplicate_data_keys.contains(key))
        {
            return true;
        }
        self.data_segs_by_key.get(key).is_some_and(|segs| {
            segs.iter()
                .any(|&id| id != live_seg_id && self.segments.contains_key(&id))
        })
    }

    pub(super) fn mark_live_key(&mut self, seg_id: u64, key: ColdCacheKey, last_access: u128) {
        if let Some(seg) = self.segments.get_mut(&seg_id) {
            seg.live_keys.insert(key);
            if last_access > seg.max_last_access {
                seg.max_last_access = last_access;
            }
        }
    }

    pub(super) fn record_live_key(&mut self, seg_id: u64, key: ColdCacheKey, last_access: u128) {
        self.record_data_key(seg_id, key);
        self.mark_live_key(seg_id, key, last_access);
    }

    /// Returns `true` if any surviving `.coldseg` segment still carries an
    /// on-disk data record for `key` (including superseded older copies).
    pub(super) fn has_any_data_seg(&self, key: &ColdCacheKey) -> bool {
        self.data_segs_by_key
            .get(key)
            .is_some_and(|segs| segs.iter().any(|id| self.segments.contains_key(id)))
    }

    /// Return all surviving segment IDs (excluding `tomb_seg_id`) that hold an
    /// on-disk data record for `key`.
    pub(super) fn tombstone_deps_for_key(&self, key: &ColdCacheKey, tomb_seg_id: u64) -> Vec<u64> {
        let Some(segs) = self.data_segs_by_key.get(key) else {
            return Vec::new();
        };
        segs.iter()
            .copied()
            .filter(|&id| id != tomb_seg_id && self.segments.contains_key(&id))
            .collect()
    }

    pub(super) fn touch_segment(&mut self, seg_id: u64, last_access: u128) {
        if let Some(seg) = self.segments.get_mut(&seg_id)
            && last_access > seg.max_last_access
        {
            seg.max_last_access = last_access;
        }
    }

    /// Clear `removed_seg_id` from every surviving segment's `tombstone_deps`
    /// and from `data_segs_by_key`.
    pub(super) fn on_segment_removed(&mut self, removed_seg_id: u64) {
        for seg in self.segments.values_mut() {
            seg.tombstone_deps.remove(&removed_seg_id);
        }
        self.data_segs_by_key.retain(|_, segs| {
            segs.remove(&removed_seg_id);
            !segs.is_empty()
        });
    }

    /// Reap all non-busy, unlocked, unchanged dead segments (0 live keys, 0
    /// surviving `tombstone_deps`), cascading until fixed point.
    ///
    /// `try_unlink` MUST acquire the exclusive lock, revalidate canonical
    /// identity & exact on-disk length (`file_len == write_cursor`), and confirm
    /// the on-disk unlink succeeded BEFORE returning `true`. A segment is removed
    /// from `self.segments` and cleared from dependent `tombstone_deps` ONLY
    /// after `try_unlink` returns `true` — so a failed unlink on an older
    /// segment can never cascade-unlink a newer covering tombstone segment.
    ///
    /// Returns the total reclaimed disk bytes (`sum(write_cursor)`).
    pub(super) fn reap_dead_segments(
        &mut self,
        mut try_unlink: impl FnMut(&mut SegmentMeta) -> bool,
    ) -> u64 {
        let mut reclaimed_bytes = 0u64;
        let mut unreapable = HashSet::new();
        loop {
            let next_dead = self
                .segments
                .values()
                .find(|seg| {
                    seg.live_keys.is_empty()
                        && !unreapable.contains(&seg.id)
                        && !self.is_busy_active(seg.id)
                        && !seg.has_live_tombstone_deps(&self.segments)
                })
                .map(|seg| seg.id);
            let Some(dead_id) = next_dead else {
                break;
            };
            let unlinked = self.segments.get_mut(&dead_id).is_some_and(&mut try_unlink);
            if !unlinked {
                unreapable.insert(dead_id);
                continue;
            }
            if let Some(seg) = self.segments.remove(&dead_id) {
                if self.active_seg_id == Some(dead_id) {
                    self.active_seg_id = None;
                }
                self.on_segment_removed(dead_id);
                reclaimed_bytes = reclaimed_bytes.saturating_add(seg.write_cursor);
            }
        }
        reclaimed_bytes
    }

    /// Removes `key` from `seg_id`'s live set and reaps any segments that are
    /// now dead (confirming each on-disk unlink via `try_unlink` before
    /// cascading). Returns total reclaimed disk bytes.
    pub(super) fn remove_live_key_and_reap_dead(
        &mut self,
        seg_id: u64,
        key: &ColdCacheKey,
        try_unlink: impl FnMut(&mut SegmentMeta) -> bool,
    ) -> u64 {
        if let Some(seg) = self.segments.get_mut(&seg_id) {
            seg.live_keys.remove(key);
        }
        self.reap_dead_segments(try_unlink)
    }

    /// Finds all sink strongly-connected components of size `>= 2` in the
    /// surviving `tombstone_deps` graph (iterative Kosaraju's algorithm).
    ///
    /// A sink cycle `C` (`|C| >= 2`) has no outgoing `tombstone_deps` edge to
    /// any surviving segment outside `C`. Such cycles can only arise when two
    /// concurrent managers append interleaved data + tombstones to overlapping
    /// active segments; acyclic reaping/eviction cannot make progress on `C`
    /// one segment at a time without crash-safely publishing a covering
    /// tombstone segment first.
    pub(super) fn find_sink_tombstone_cycles(&self) -> Vec<Vec<u64>> {
        if self.segments.len() < 2 {
            return Vec::new();
        }
        let nodes: Vec<u64> = self.segments.keys().copied().collect();
        let mut adj: HashMap<u64, Vec<u64>> = HashMap::with_capacity(nodes.len());
        let mut rev_adj: HashMap<u64, Vec<u64>> = HashMap::with_capacity(nodes.len());
        for (&id, seg) in &self.segments {
            let mut deps: Vec<u64> = seg
                .tombstone_deps
                .iter()
                .copied()
                .filter(|&dep| dep != id && self.segments.contains_key(&dep))
                .collect();
            deps.sort_unstable();
            for &dep in &deps {
                rev_adj.entry(dep).or_default().push(id);
            }
            adj.insert(id, deps);
        }

        // Pass 1: iterative DFS on `adj` to record finishing order.
        let mut visited: HashSet<u64> = HashSet::with_capacity(nodes.len());
        let mut order: Vec<u64> = Vec::with_capacity(nodes.len());
        for &start in &nodes {
            if !visited.insert(start) {
                continue;
            }
            let mut stack: Vec<(u64, usize)> = vec![(start, 0)];
            while let Some((u, idx)) = stack.last_mut() {
                let u_val = *u;
                let next_v = adj.get(&u_val).and_then(|ns| ns.get(*idx).copied());
                if let Some(v) = next_v {
                    *idx += 1;
                    if visited.insert(v) {
                        stack.push((v, 0));
                    }
                } else {
                    order.push(u_val);
                    stack.pop();
                }
            }
        }

        // Pass 2: iterative DFS on `rev_adj` in reverse finishing order to
        // extract SCCs, keeping only sink SCCs of size >= 2.
        let mut assigned: HashSet<u64> = HashSet::with_capacity(nodes.len());
        let mut sink_cycles: Vec<Vec<u64>> = Vec::new();
        for start in order.into_iter().rev() {
            if !assigned.insert(start) {
                continue;
            }
            let mut comp: Vec<u64> = Vec::new();
            let mut stack: Vec<u64> = vec![start];
            while let Some(u) = stack.pop() {
                comp.push(u);
                if let Some(rev_ns) = rev_adj.get(&u) {
                    for &prev in rev_ns {
                        if assigned.insert(prev) {
                            stack.push(prev);
                        }
                    }
                }
            }
            if comp.len() >= 2 {
                let comp_set: HashSet<u64> = comp.iter().copied().collect();
                let is_sink = comp.iter().all(|u| {
                    adj.get(u)
                        .is_none_or(|ns| ns.iter().all(|dep| comp_set.contains(dep)))
                });
                if is_sink {
                    comp.sort_unstable();
                    sink_cycles.push(comp);
                }
            }
        }
        sink_cycles
    }
}

pub(super) fn segment_file_name(seg_id: u64) -> String {
    format!("{SEG_PREFIX}{seg_id:016x}{SEG_SUFFIX}")
}

/// Private staging temp filename for a segment whose Page 0 + first batch are
/// being written and `fsync`ed before atomic no-clobber publication.
pub(super) fn segment_temp_file_name(seg_id: u64, pid: u32, nonce: u64) -> String {
    format!("{SEG_TEMP_PREFIX}{seg_id:016x}.{pid}.{nonce}{SEG_TEMP_SUFFIX}")
}

/// Strict parser for `.seg-{16 lowercase hex}.{pid}.{nonce}.tmp`, returning `pid`.
pub(super) fn parse_segment_temp_pid(name: &str) -> Option<u32> {
    let body = name
        .strip_prefix(SEG_TEMP_PREFIX)?
        .strip_suffix(SEG_TEMP_SUFFIX)?;
    let mut parts = body.split('.');
    let (Some(seg_hex), Some(pid_str), Some(nonce_str), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return None;
    };
    if seg_hex.len() != 16
        || !seg_hex
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        || nonce_str.is_empty()
        || !nonce_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    pid_str.parse::<u32>().ok()
}

/// Strict parser for `seg-{16 lowercase hex}.coldseg`.
pub(super) fn parse_segment_file_name(name: &str) -> Option<u64> {
    let hex = name.strip_prefix(SEG_PREFIX)?.strip_suffix(SEG_SUFFIX)?;
    if hex.len() != 16 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

pub(super) fn record_slot_bytes(payload_len: usize) -> Option<u64> {
    let raw = RECORD_HEADER_BYTES.checked_add(payload_len)?;
    let aligned = raw.checked_next_multiple_of(IO_ALIGN)?;
    u64::try_from(aligned).ok()
}

fn sha256_prefix8(bytes: &[u8]) -> [u8; 8] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest[..8]);
    out
}

/// Build Page 0 (`16 KiB` aligned) for a brand-new segment file.
pub(super) fn encode_segment_header(seg_id: u64, created_ns: u128) -> io::Result<AlignedIoBuf> {
    let mut buf = AlignedIoBuf::new(IO_ALIGN)?;
    let dst = buf.as_mut_slice();
    dst[0..8].copy_from_slice(SEG_MAGIC);
    dst[8..12].copy_from_slice(&SEG_VERSION.to_le_bytes());
    dst[12..16].copy_from_slice(&(IO_ALIGN as u32).to_le_bytes());
    dst[16..24].copy_from_slice(&seg_id.to_le_bytes());
    dst[24..40].copy_from_slice(&created_ns.to_le_bytes());
    let digest = sha256_prefix8(&dst[0..40]);
    dst[40..48].copy_from_slice(&digest);
    Ok(buf)
}

/// Validate Page 0 of a segment file, returning `(seg_id, created_ns)`.
pub(super) fn decode_segment_header(page0: &[u8]) -> Option<(u64, u128)> {
    if page0.len() < 48 || &page0[0..8] != SEG_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(page0[8..12].try_into().ok()?);
    let align = u32::from_le_bytes(page0[12..16].try_into().ok()?);
    if version != SEG_VERSION || align != IO_ALIGN as u32 {
        return None;
    }
    let expected = sha256_prefix8(&page0[0..40]);
    if page0[40..48] != expected {
        return None;
    }
    let seg_id = u64::from_le_bytes(page0[16..24].try_into().ok()?);
    let created_ns = u128::from_le_bytes(page0[24..40].try_into().ok()?);
    Some((seg_id, created_ns))
}

/// Encode a single KV block payload into a legacy v1 16 KiB-aligned segment
/// record buffer (`REC_FLAG_DATA = 0`, 128-byte header with 8-byte SHA-256
/// prefix digest). Retained for backward-compatibility tests.
#[cfg(test)]
pub(super) fn encode_record_aligned(
    key: ColdCacheKey,
    fingerprint: ColdCacheFingerprint,
    payload: &[u8],
    last_access: u128,
) -> io::Result<(AlignedIoBuf, u64)> {
    let slot_bytes = record_slot_bytes(payload.len())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "segment record overflow"))?;
    let slot_usize = usize::try_from(slot_bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "segment record size overflow"))?;
    let mut buf = AlignedIoBuf::new(slot_usize)?;
    let dst = buf.as_mut_slice();
    dst[0..8].copy_from_slice(REC_MAGIC);
    dst[8..12].copy_from_slice(&REC_FLAG_DATA.to_le_bytes());
    dst[12..16].copy_from_slice(&0u32.to_le_bytes()); // reserved
    dst[16..48].copy_from_slice(key.as_bytes());
    dst[48..80].copy_from_slice(fingerprint.as_bytes());
    dst[80..88].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    dst[88..96].copy_from_slice(&slot_bytes.to_le_bytes());
    dst[96..112].copy_from_slice(&last_access.to_le_bytes());
    let hdr_digest = sha256_prefix8(&dst[0..112]);
    let pay_digest = sha256_prefix8(payload);
    dst[112..120].copy_from_slice(&hdr_digest);
    dst[120..128].copy_from_slice(&pay_digest);
    dst[RECORD_HEADER_BYTES..RECORD_HEADER_BYTES + payload.len()].copy_from_slice(payload);
    Ok((buf, slot_bytes))
}

/// Encode a single KV block payload directly into a 16 KiB-aligned v1 segment
/// record buffer (`REC_FLAG_DATA = 0`, 128-byte header). `write_payload`
/// writes the exact `payload_len` bytes straight into `[128..128 + payload_len)`,
/// eliminating any intermediate `Vec<u8>` allocation or second full memcpy
/// while keeping 100% rollback compatibility with older binaries.
pub(super) fn encode_record_aligned_in_place(
    key: ColdCacheKey,
    fingerprint: ColdCacheFingerprint,
    last_access: u128,
    payload_len: usize,
    write_payload: impl FnOnce(&mut [u8]),
) -> io::Result<(AlignedIoBuf, u64)> {
    let slot_bytes = record_slot_bytes(payload_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "segment record overflow"))?;
    let slot_usize = usize::try_from(slot_bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "segment record size overflow"))?;
    let mut buf = AlignedIoBuf::new(slot_usize)?;
    let dst = buf.as_mut_slice();
    let payload_end = RECORD_HEADER_BYTES + payload_len;
    write_payload(&mut dst[RECORD_HEADER_BYTES..payload_end]);
    let pay_digest = sha256_prefix8(&dst[RECORD_HEADER_BYTES..payload_end]);
    dst[0..8].copy_from_slice(REC_MAGIC);
    dst[8..12].copy_from_slice(&REC_FLAG_DATA.to_le_bytes());
    dst[12..16].copy_from_slice(&0u32.to_le_bytes()); // reserved
    dst[16..48].copy_from_slice(key.as_bytes());
    dst[48..80].copy_from_slice(fingerprint.as_bytes());
    dst[80..88].copy_from_slice(&(payload_len as u64).to_le_bytes());
    dst[88..96].copy_from_slice(&slot_bytes.to_le_bytes());
    dst[96..112].copy_from_slice(&last_access.to_le_bytes());
    let hdr_digest = sha256_prefix8(&dst[0..112]);
    dst[112..120].copy_from_slice(&hdr_digest);
    dst[120..128].copy_from_slice(&pay_digest);
    Ok((buf, slot_bytes))
}

/// Rewrite `last_access` and recompute `hdr_digest` in place on the first
/// 16 KiB page of a validated v1 data record (leaving payload bytes and
/// `pay_digest` untouched). Returns `false` if `page` does not begin with a
/// valid non-tombstone header.
pub(super) fn rewrite_record_header_last_access(page: &mut [u8], new_last_access: u128) -> bool {
    if page.len() < RECORD_HEADER_BYTES {
        return false;
    }
    let Some(hdr) = parse_record_header(page) else {
        return false;
    };
    if hdr.is_tombstone {
        return false;
    }
    page[96..112].copy_from_slice(&new_last_access.to_le_bytes());
    let hdr_digest = sha256_prefix8(&page[0..112]);
    page[112..120].copy_from_slice(&hdr_digest);
    true
}

/// Encode a 16 KiB-aligned durable tombstone record (`REC_FLAG_TOMBSTONE = 1`,
/// `payload_len = 0`) so deleted keys inside shared segments never resurrect on
/// restart.
pub(super) fn encode_tombstone_aligned(
    key: ColdCacheKey,
    deleted_at: u128,
) -> io::Result<AlignedIoBuf> {
    let mut buf = AlignedIoBuf::new(IO_ALIGN)?;
    let dst = buf.as_mut_slice();
    dst[0..8].copy_from_slice(REC_MAGIC);
    dst[8..12].copy_from_slice(&REC_FLAG_TOMBSTONE.to_le_bytes());
    dst[12..16].copy_from_slice(&0u32.to_le_bytes()); // reserved
    dst[16..48].copy_from_slice(key.as_bytes());
    // bytes [48..80] stay zeroed (fingerprint-independent key deletion)
    dst[80..88].copy_from_slice(&0u64.to_le_bytes()); // payload_len = 0
    dst[88..96].copy_from_slice(&TOMBSTONE_SLOT_BYTES.to_le_bytes());
    dst[96..112].copy_from_slice(&deleted_at.to_le_bytes());
    let hdr_digest = sha256_prefix8(&dst[0..112]);
    let pay_digest = sha256_prefix8(&[]);
    dst[112..120].copy_from_slice(&hdr_digest);
    dst[120..128].copy_from_slice(&pay_digest);
    Ok(buf)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ParsedRecordHeader {
    pub key: ColdCacheKey,
    pub fingerprint: ColdCacheFingerprint,
    pub payload_len: u64,
    pub slot_bytes: u64,
    pub last_access: u128,
    pub payload_digest: [u8; 8],
    pub is_tombstone: bool,
}

pub(super) fn parse_record_header(buf: &[u8]) -> Option<ParsedRecordHeader> {
    if buf.len() < RECORD_HEADER_BYTES || &buf[0..8] != REC_MAGIC {
        return None;
    }
    let flags = u32::from_le_bytes(buf[8..12].try_into().ok()?);
    let is_tombstone = match flags {
        REC_FLAG_DATA => false,
        REC_FLAG_TOMBSTONE => true,
        _ => return None,
    };
    let expected_hdr = sha256_prefix8(&buf[0..112]);
    if buf[112..120] != expected_hdr {
        return None;
    }
    let mut payload_digest = [0u8; 8];
    payload_digest.copy_from_slice(&buf[120..128]);
    let mut key_bytes = [0u8; 32];
    key_bytes.copy_from_slice(&buf[16..48]);
    let mut fp_bytes = [0u8; 32];
    fp_bytes.copy_from_slice(&buf[48..80]);
    let payload_len = u64::from_le_bytes(buf[80..88].try_into().ok()?);
    let slot_bytes = u64::from_le_bytes(buf[88..96].try_into().ok()?);
    let last_access = u128::from_le_bytes(buf[96..112].try_into().ok()?);

    if is_tombstone && (payload_len != 0 || slot_bytes != TOMBSTONE_SLOT_BYTES) {
        return None;
    }
    let payload_usize = usize::try_from(payload_len).ok()?;
    let expected_slot = record_slot_bytes(payload_usize)?;
    if slot_bytes != expected_slot || slot_bytes < IO_ALIGN as u64 {
        return None;
    }
    Some(ParsedRecordHeader {
        key: ColdCacheKey(key_bytes),
        fingerprint: ColdCacheFingerprint(fp_bytes),
        payload_len,
        slot_bytes,
        last_access,
        payload_digest,
        is_tombstone,
    })
}

/// Validate a full record buffer's payload digest and return the exact payload slice.
pub(super) fn verify_record_payload<'a>(
    hdr: &ParsedRecordHeader,
    record_buf: &'a [u8],
) -> Option<&'a [u8]> {
    let payload_len = usize::try_from(hdr.payload_len).ok()?;
    let end = RECORD_HEADER_BYTES.checked_add(payload_len)?;
    if record_buf.len() < end {
        return None;
    }
    let payload = &record_buf[RECORD_HEADER_BYTES..end];
    if sha256_prefix8(payload) != hdr.payload_digest {
        return None;
    }
    Some(payload)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RecoveredRecord {
    pub key: ColdCacheKey,
    pub offset: u64,
    pub payload_len: u64,
    pub slot_bytes: u64,
    pub last_access: u128,
    pub is_tombstone: bool,
}

/// Walk a `.coldseg` file on startup using 16 KiB-aligned `pread`s.
///
/// Validates Page 0 (`MLXCSEG1`) and walks record headers sequentially, stopping
/// cleanly at the first torn/corrupted tail record. Also verifies the payload
/// digest of the final scanned record so a mid-payload power-loss tear at the
/// tail is discarded on recovery without reading every record body up front.
///
/// Returns `(created_ns, clean_cursor, records)` or `None` if Page 0 is corrupt.
pub(super) fn scan_segment_for_recovery(
    file: &File,
    expected_seg_id: u64,
    file_len: u64,
) -> Option<(u128, u64, Vec<RecoveredRecord>)> {
    if file_len < SEGMENT_HEADER_BYTES {
        return None;
    }
    let mut page = AlignedIoBuf::new(IO_ALIGN).ok()?;
    if pread_exact(file, 0, page.as_mut_slice()).is_err() {
        return None;
    }
    let (seg_id, created_ns) = decode_segment_header(page.as_slice())?;
    if seg_id != expected_seg_id {
        return None;
    }

    let mut records: Vec<(RecoveredRecord, ParsedRecordHeader)> = Vec::new();
    let mut offset = SEGMENT_HEADER_BYTES;
    while offset.saturating_add(IO_ALIGN as u64) <= file_len {
        let got = pread_up_to(file, offset, page.as_mut_slice()).ok()?;
        if got < IO_ALIGN {
            break;
        }
        let Some(hdr) = parse_record_header(page.as_slice()) else {
            break;
        };
        let Some(next_offset) = offset.checked_add(hdr.slot_bytes) else {
            break;
        };
        if next_offset > file_len {
            break;
        }
        records.push((
            RecoveredRecord {
                key: hdr.key,
                offset,
                payload_len: hdr.payload_len,
                slot_bytes: hdr.slot_bytes,
                last_access: hdr.last_access,
                is_tombstone: hdr.is_tombstone,
            },
            hdr,
        ));
        offset = next_offset;
    }

    // Verify the final record's full payload digest so a torn tail whose header
    // landed before its body is dropped cleanly on startup.
    while let Some((rec, hdr)) = records.last().copied() {
        let slot_usize = match usize::try_from(rec.slot_bytes) {
            Ok(v) => v,
            Err(_) => {
                records.pop();
                offset = rec.offset;
                continue;
            }
        };
        let valid = AlignedIoBuf::new(slot_usize).ok().is_some_and(|mut full| {
            pread_exact(file, rec.offset, &mut full.as_mut_slice()[..slot_usize]).is_ok()
                && verify_record_payload(&hdr, &full.as_slice()[..slot_usize]).is_some()
        });
        if valid {
            break;
        }
        records.pop();
        offset = rec.offset;
    }

    let out = records.into_iter().map(|(rec, _)| rec).collect();
    Some((created_ns, offset, out))
}

/// Returns `true` ONLY when `[write_cursor..file_len)` contains no committed
/// valid record (either `file_len == write_cursor`, or any bytes beyond
/// `write_cursor` are an incomplete/corrupt torn tail).
///
/// Fails closed (`false`) on unexpected file shrinkage, allocation failure, or
/// read error so a stale manager never unlinks a segment that another manager
/// appended committed blocks or tombstones to.
pub(super) fn tail_has_no_committed_record(file: &File, write_cursor: u64, file_len: u64) -> bool {
    if file_len == write_cursor {
        return true;
    }
    if file_len < write_cursor {
        return false;
    }
    if file_len.saturating_sub(write_cursor) < IO_ALIGN as u64 {
        return true;
    }
    let Ok(mut page) = AlignedIoBuf::new(IO_ALIGN) else {
        return false;
    };
    if pread_exact(file, write_cursor, page.as_mut_slice()).is_err() {
        return false;
    }
    let Some(hdr) = parse_record_header(page.as_slice()) else {
        return true;
    };
    let Some(record_end) = write_cursor.checked_add(hdr.slot_bytes) else {
        return true;
    };
    if record_end > file_len {
        return true;
    }
    if hdr.slot_bytes == IO_ALIGN as u64 {
        return verify_record_payload(&hdr, page.as_slice()).is_none();
    }
    let Ok(slot_usize) = usize::try_from(hdr.slot_bytes) else {
        return false;
    };
    let Ok(mut full) = AlignedIoBuf::new(slot_usize) else {
        return false;
    };
    if pread_exact(file, write_cursor, &mut full.as_mut_slice()[..slot_usize]).is_err() {
        return false;
    }
    verify_record_payload(&hdr, &full.as_slice()[..slot_usize]).is_none()
}
