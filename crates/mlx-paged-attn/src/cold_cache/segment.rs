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

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use super::aligned_io::{AlignedIoBuf, IO_ALIGN, pread_exact, pread_up_to};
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

const SEG_MAGIC: &[u8; 8] = b"MLXCSEG1";
const REC_MAGIC: &[u8; 8] = b"MLXCREC1";
const SEG_VERSION: u32 = 1;
const SEG_PREFIX: &str = "seg-";
const SEG_SUFFIX: &str = ".coldseg";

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
    /// [`super::ColdCacheManager::open_default_at`]: `Segmented` with 256 MiB
    /// segments, overridable via `MLX_COLD_CACHE_MODE=per_object` and
    /// `MLX_COLD_CACHE_SEGMENT_BYTES=<bytes>`.
    pub(super) fn from_env_default() -> Self {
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
    pub max_last_access: u128,
    pub live_keys: HashSet<ColdCacheKey>,
}

/// Table of all open `.coldseg` segments in a cache directory.
#[derive(Default)]
pub(super) struct SegmentTable {
    pub segments: BTreeMap<u64, SegmentMeta>,
    pub active_seg_id: Option<u64>,
    /// True while the writer thread has an uncommitted `pwritev`+`fsync` in
    /// flight on `active_seg_id` outside the `index` lock.
    pub active_seg_busy: bool,
    pub next_seg_id: u64,
}

impl SegmentTable {
    pub(super) fn allocate_seg_id(&mut self) -> u64 {
        let id = self.next_seg_id;
        self.next_seg_id = self.next_seg_id.saturating_add(1);
        id
    }

    pub(super) fn is_busy_active(&self, seg_id: u64) -> bool {
        self.active_seg_busy && self.active_seg_id == Some(seg_id)
    }

    pub(super) fn record_live_key(&mut self, seg_id: u64, key: ColdCacheKey, last_access: u128) {
        if let Some(seg) = self.segments.get_mut(&seg_id) {
            seg.live_keys.insert(key);
            if last_access > seg.max_last_access {
                seg.max_last_access = last_access;
            }
        }
    }

    pub(super) fn touch_segment(&mut self, seg_id: u64, last_access: u128) {
        if let Some(seg) = self.segments.get_mut(&seg_id)
            && last_access > seg.max_last_access
        {
            seg.max_last_access = last_access;
        }
    }

    /// Removes `key` from `seg_id`'s live set. Returns `Some((file_name, write_cursor))`
    /// if the segment is now dead (`live_keys.is_empty()`), not busy, and safe to
    /// unlink immediately (removing it from `self.segments` and clearing
    /// `active_seg_id` if applicable).
    pub(super) fn remove_live_key_and_take_if_dead(
        &mut self,
        seg_id: u64,
        key: &ColdCacheKey,
    ) -> Option<(String, u64)> {
        let is_dead_and_reclaimable = {
            let seg = self.segments.get_mut(&seg_id)?;
            seg.live_keys.remove(key);
            seg.live_keys.is_empty() && !self.is_busy_active(seg_id)
        };
        if is_dead_and_reclaimable {
            let seg = self.segments.remove(&seg_id)?;
            if self.active_seg_id == Some(seg_id) {
                self.active_seg_id = None;
            }
            return Some((seg.file_name, seg.write_cursor));
        }
        None
    }
}

pub(super) fn segment_file_name(seg_id: u64) -> String {
    format!("{SEG_PREFIX}{seg_id:016x}{SEG_SUFFIX}")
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

/// Encode a single KV block payload into a 16 KiB-aligned segment record buffer.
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
    dst[8..12].copy_from_slice(&0u32.to_le_bytes()); // flags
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

#[derive(Clone, Copy, Debug)]
pub(super) struct ParsedRecordHeader {
    pub key: ColdCacheKey,
    pub fingerprint: ColdCacheFingerprint,
    pub payload_len: u64,
    pub slot_bytes: u64,
    pub last_access: u128,
    pub payload_digest: [u8; 8],
}

pub(super) fn parse_record_header(buf: &[u8]) -> Option<ParsedRecordHeader> {
    if buf.len() < RECORD_HEADER_BYTES || &buf[0..8] != REC_MAGIC {
        return None;
    }
    let flags = u32::from_le_bytes(buf[8..12].try_into().ok()?);
    if flags != 0 {
        return None;
    }
    let expected_hdr = sha256_prefix8(&buf[0..112]);
    if buf[112..120] != expected_hdr {
        return None;
    }
    let mut key_bytes = [0u8; 32];
    key_bytes.copy_from_slice(&buf[16..48]);
    let mut fp_bytes = [0u8; 32];
    fp_bytes.copy_from_slice(&buf[48..80]);
    let payload_len = u64::from_le_bytes(buf[80..88].try_into().ok()?);
    let slot_bytes = u64::from_le_bytes(buf[88..96].try_into().ok()?);
    let last_access = u128::from_le_bytes(buf[96..112].try_into().ok()?);
    let mut payload_digest = [0u8; 8];
    payload_digest.copy_from_slice(&buf[120..128]);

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
