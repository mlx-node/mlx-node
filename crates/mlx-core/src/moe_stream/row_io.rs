//! Shared row-streaming primitives used across Engram (`hy_v4_flash`,
//! `deepseek_v41`) and PLE (`qwen4_exp`) row readers:
//!
//! - 16 KiB-aligned & unaligned span coalescing with `MAX_COALESCE_GAP = 32 KiB`
//!   gap bridging up to `MAX_COALESCE_BYTES = 256 KiB`.
//! - Bounded raw-row LRU cache ([`RowLruCache`]) with [`RowLruCache::evict_to`]
//!   heap reclamation under memory pressure.
//! - Lightweight [`FileIdentityGuard`] (`fstat` dev/ino/len/mtime verification)
//!   so in-place checkpoint overwrites fail fast instead of decoding corrupt rows.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

use crate::cold_tier::ShardIdentity;

/// Page alignment for uncached `F_NOCACHE` / `FILE_FLAG_NO_BUFFERING` reads (16 KiB).
pub const ROW_IO_ALIGN: u64 = 16 << 10;
/// Maximum byte gap bridged when coalescing adjacent row reads (32 KiB).
pub const MAX_COALESCE_GAP: u64 = 32 << 10;
/// Maximum total length of a single coalesced span read (256 KiB).
pub const MAX_COALESCE_BYTES: u64 = 256 << 10;

const NONE: u32 = u32::MAX;
/// Per-entry HashMap overhead accounted alongside `row_bytes` and `LruNode` (12 B):
/// at `row_bytes = 96`, 128 B/entry fits 2,097,152 rows inside 256 MiB.
const CACHE_INDEX_OVERHEAD: usize = 20;

/// One coalesced 16 KiB-aligned page read covering one or more sorted unique
/// miss row IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageSpan {
    pub start: u64,
    pub end: u64,
    pub rows: Vec<u32>,
}

/// Coalesces unique miss row IDs into 16 KiB-aligned windows clipped at
/// `file_len`, bridging gaps up to [`MAX_COALESCE_GAP`] (32 KiB) whenever the
/// merged span length stays at most [`MAX_COALESCE_BYTES`] (256 KiB).
pub fn coalesce_spans(
    miss_ids: &[u32],
    base: u64,
    row_bytes: usize,
    file_len: u64,
) -> Vec<PageSpan> {
    if miss_ids.is_empty() || row_bytes == 0 {
        return Vec::new();
    }
    let mut sorted = miss_ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let stride = row_bytes as u64;
    let mut spans: Vec<PageSpan> = Vec::new();
    for id in sorted {
        let off = base + u64::from(id) * stride;
        let win_start = off & !(ROW_IO_ALIGN - 1);
        let win_end = (off + stride)
            .checked_next_multiple_of(ROW_IO_ALIGN)
            .unwrap_or(file_len)
            .min(file_len);
        if let Some(cur) = spans.last_mut()
            && win_start <= cur.end.saturating_add(MAX_COALESCE_GAP)
        {
            let merged_end = cur.end.max(win_end);
            if merged_end.saturating_sub(cur.start) <= MAX_COALESCE_BYTES {
                cur.end = merged_end;
                cur.rows.push(id);
                continue;
            }
        }
        spans.push(PageSpan {
            start: win_start,
            end: win_end,
            rows: vec![id],
        });
    }
    spans
}

/// One coalesced unaligned byte span `[start_off, end_off)` covering a
/// contiguous slice `lo..hi` of sorted row tasks (used for page-cached
/// `F_RDAHEAD = 0` PLE reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawSpan {
    pub start_off: u64,
    pub end_off: u64,
    pub lo: usize,
    pub hi: usize,
}

impl RawSpan {
    #[inline]
    pub fn len(&self) -> usize {
        (self.end_off - self.start_off) as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.end_off <= self.start_off
    }
}

/// Coalesces strictly ascending `(start_off, end_off)` byte ranges into
/// [`RawSpan`]s bridging gaps up to [`MAX_COALESCE_GAP`] (32 KiB) within
/// [`MAX_COALESCE_BYTES`] (256 KiB).
pub fn coalesce_unaligned_spans(sorted_ranges: &[(u64, u64)]) -> Vec<RawSpan> {
    if sorted_ranges.is_empty() {
        return Vec::new();
    }
    let mut spans: Vec<RawSpan> = Vec::new();
    for (idx, &(start, end)) in sorted_ranges.iter().enumerate() {
        if let Some(cur) = spans.last_mut()
            && start >= cur.start_off
            && start <= cur.end_off.saturating_add(MAX_COALESCE_GAP)
        {
            let merged_end = cur.end_off.max(end);
            if merged_end.saturating_sub(cur.start_off) <= MAX_COALESCE_BYTES {
                cur.end_off = merged_end;
                cur.hi = idx + 1;
                continue;
            }
        }
        spans.push(RawSpan {
            start_off: start,
            end_off: end,
            lo: idx,
            hi: idx + 1,
        });
    }
    spans
}

struct LruNode {
    key: u32,
    prev: u32,
    next: u32,
}

/// Bounded raw-row LRU cache backed by a flat byte slab + intrusive
/// doubly-linked list, with [`Self::evict_to`] memory-pressure release.
pub struct RowLruCache {
    row_bytes: usize,
    cap: usize,
    head: u32,
    tail: u32,
    nodes: Vec<LruNode>,
    slab: Vec<u8>,
    index: HashMap<u32, u32>,
}

impl RowLruCache {
    pub fn new(cap_rows: usize, row_bytes: usize) -> Self {
        let cap = if row_bytes == 0 {
            0
        } else {
            cap_rows.min((NONE - 1) as usize)
        };
        Self {
            row_bytes,
            cap,
            head: NONE,
            tail: NONE,
            nodes: Vec::new(),
            slab: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub fn from_budget_bytes(budget_bytes: usize, row_bytes: usize) -> Self {
        if budget_bytes == 0 || row_bytes == 0 {
            return Self::new(0, row_bytes);
        }
        let entry_bytes = Self::entry_bytes(row_bytes);
        Self::new(budget_bytes / entry_bytes, row_bytes)
    }

    #[inline]
    pub const fn entry_bytes(row_bytes: usize) -> usize {
        row_bytes + std::mem::size_of::<LruNode>() + CACHE_INDEX_OVERHEAD
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    pub fn contains(&self, row_id: u32) -> bool {
        self.index.contains_key(&row_id)
    }

    /// Estimated heap bytes currently held by this cache (allocated slab + nodes + index).
    #[inline]
    pub fn estimated_bytes(&self) -> usize {
        self.slab.capacity()
            + self.nodes.capacity() * std::mem::size_of::<LruNode>()
            + self.index.capacity() * CACHE_INDEX_OVERHEAD
    }

    /// Logical bytes of live entries currently stored.
    #[inline]
    pub fn live_bytes(&self) -> usize {
        self.index
            .len()
            .saturating_mul(Self::entry_bytes(self.row_bytes))
    }

    fn move_to_front(&mut self, slot: u32) {
        if self.head == slot {
            return;
        }
        let prev = self.nodes[slot as usize].prev;
        let next = self.nodes[slot as usize].next;
        if prev != NONE {
            self.nodes[prev as usize].next = next;
        }
        if next != NONE {
            self.nodes[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        let old_head = self.head;
        self.nodes[slot as usize].prev = NONE;
        self.nodes[slot as usize].next = old_head;
        if old_head != NONE {
            self.nodes[old_head as usize].prev = slot;
        }
        self.head = slot;
    }

    pub fn get(&mut self, row_id: u32) -> Option<&[u8]> {
        if self.cap == 0 {
            return None;
        }
        let &slot = self.index.get(&row_id)?;
        self.move_to_front(slot);
        let off = slot as usize * self.row_bytes;
        Some(&self.slab[off..off + self.row_bytes])
    }

    pub fn insert(&mut self, row_id: u32, raw: &[u8]) {
        if self.cap == 0 || raw.len() != self.row_bytes {
            return;
        }
        if let Some(&slot) = self.index.get(&row_id) {
            let off = slot as usize * self.row_bytes;
            self.slab[off..off + self.row_bytes].copy_from_slice(raw);
            self.move_to_front(slot);
            return;
        }
        if self.nodes.len() < self.cap {
            if self.nodes.len() == self.nodes.capacity() {
                // Bounded geometric growth avoids both eager allocation on small tables
                // and Vec 2x overshoot past the configured MiB cap.
                let next_cap = (self.nodes.capacity().max(64) * 2).min(self.cap);
                let add = next_cap - self.nodes.len();
                self.nodes.reserve_exact(add);
                self.slab.reserve_exact(add * self.row_bytes);
            }
            let slot = self.nodes.len() as u32;
            let old_head = self.head;
            self.nodes.push(LruNode {
                key: row_id,
                prev: NONE,
                next: old_head,
            });
            self.slab.extend_from_slice(raw);
            if old_head != NONE {
                self.nodes[old_head as usize].prev = slot;
            } else {
                self.tail = slot;
            }
            self.head = slot;
            self.index.insert(row_id, slot);
            return;
        }
        let slot = self.tail;
        let evicted = self.nodes[slot as usize].key;
        self.index.remove(&evicted);
        self.nodes[slot as usize].key = row_id;
        let off = slot as usize * self.row_bytes;
        self.slab[off..off + self.row_bytes].copy_from_slice(raw);
        self.index.insert(row_id, slot);
        self.move_to_front(slot);
    }

    /// Evict least-recently-used rows until memory usage is at or below
    /// `target_bytes`, returning the approximate bytes released.
    ///
    /// When `target_bytes == 0`, releases all backing heap allocations
    /// (`slab`, `nodes`, `index`) back to the allocator; subsequent inserts
    /// lazily re-grow up to `self.cap`.
    pub fn evict_to(&mut self, target_bytes: usize) -> usize {
        let before = self.estimated_bytes();
        if target_bytes == 0 {
            self.head = NONE;
            self.tail = NONE;
            self.nodes = Vec::new();
            self.slab = Vec::new();
            self.index = HashMap::new();
            return before;
        }
        if self.row_bytes == 0 || self.nodes.is_empty() {
            return 0;
        }
        let max_rows = target_bytes / Self::entry_bytes(self.row_bytes);
        if max_rows == 0 {
            return self.evict_to(0);
        }
        while self.nodes.len() > max_rows && self.tail != NONE {
            self.evict_tail_compact();
        }
        if self.nodes.len().saturating_mul(4) <= self.nodes.capacity() {
            self.nodes.shrink_to_fit();
            self.slab.shrink_to_fit();
            self.index.shrink_to_fit();
        }
        before.saturating_sub(self.estimated_bytes())
    }

    /// Remove `self.tail` and swap-compact the last dense slot into its place
    /// so `nodes` and `slab` remain contiguous.
    fn evict_tail_compact(&mut self) {
        let victim = self.tail;
        if victim == NONE {
            return;
        }
        let v_idx = victim as usize;
        let v_key = self.nodes[v_idx].key;
        let v_prev = self.nodes[v_idx].prev;
        let v_next = self.nodes[v_idx].next;
        // Unlink `victim` from the DLL.
        if v_prev != NONE {
            self.nodes[v_prev as usize].next = v_next;
        } else {
            self.head = v_next;
        }
        if v_next != NONE {
            self.nodes[v_next as usize].prev = v_prev;
        } else {
            self.tail = v_prev;
        }
        self.index.remove(&v_key);

        let last_idx = self.nodes.len() - 1;
        let last_slot = last_idx as u32;
        if victim != last_slot {
            // Move `last_slot` into `v_idx` and repair its DLL neighbor pointers + index.
            let moved_key = self.nodes[last_idx].key;
            let m_prev = self.nodes[last_idx].prev;
            let m_next = self.nodes[last_idx].next;
            self.nodes[v_idx] = LruNode {
                key: moved_key,
                prev: m_prev,
                next: m_next,
            };
            if m_prev != NONE {
                self.nodes[m_prev as usize].next = victim;
            } else {
                self.head = victim;
            }
            if m_next != NONE {
                self.nodes[m_next as usize].prev = victim;
            } else {
                self.tail = victim;
            }
            let src_off = last_idx * self.row_bytes;
            let dst_off = v_idx * self.row_bytes;
            self.slab
                .copy_within(src_off..src_off + self.row_bytes, dst_off);
            self.index.insert(moved_key, victim);
        }
        self.nodes.pop();
        self.slab.truncate(self.nodes.len() * self.row_bytes);
    }
}

/// Lightweight `fstat` identity guard (`dev`/`ino`/`len`/`mtime`) for streamed
/// weight files so in-place checkpoint overwrites or truncations fail fast
/// instead of silently decoding corrupt rows.
pub struct FileIdentityGuard {
    path: PathBuf,
    expected: ShardIdentity,
}

impl FileIdentityGuard {
    /// Capture the open file descriptor's identity (`fstat`).
    pub fn capture(path: PathBuf, file: &File) -> io::Result<Self> {
        let meta = file.metadata()?;
        Ok(Self {
            path,
            expected: ShardIdentity::from_metadata(&meta),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Verify the open descriptor's `fstat` (`dev`, `ino`, `len`, `mtime`,
    /// `mtime_nsec`) still matches the captured snapshot.
    ///
    /// Catches in-place overwrites and truncations while preserving POSIX
    /// unlinked-inode reads across atomic rename replacement.
    pub fn verify_fd(&self, file: &File) -> io::Result<()> {
        let meta = file.metadata()?;
        if ShardIdentity::from_metadata(&meta) != self.expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "streamed weight file '{}' modified in place since open (fstat mismatch)",
                    self.path.display()
                ),
            ));
        }
        Ok(())
    }

    /// Verify both the open descriptor (`fstat`) and the filesystem path
    /// (`stat`), catching atomic rename replacement as well as in-place writes.
    pub fn verify_fd_and_path(&self, file: &File) -> io::Result<()> {
        self.verify_fd(file)?;
        let path_meta = std::fs::metadata(&self.path)?;
        if ShardIdentity::from_metadata(&path_meta) != self.expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "streamed weight file '{}' replaced on disk since open",
                    self.path.display()
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn coalesce_spans_bridges_up_to_32k_gap_and_caps_at_256k() {
        const P: u64 = ROW_IO_ALIGN;
        const HD: usize = 64;
        let rpp = (P / HD as u64) as u32;

        // Gap = 16 KiB (1 page) -> bridged into [0, 3P].
        let s16 = coalesce_spans(&[0, 2 * rpp], 0, HD, 32 * P);
        assert_eq!(
            s16,
            [PageSpan {
                start: 0,
                end: 3 * P,
                rows: vec![0, 2 * rpp],
            }]
        );

        // Gap = 32 KiB (2 pages: [0, P] and [3P, 4P]) -> bridged into [0, 4P].
        let s32 = coalesce_spans(&[0, 3 * rpp], 0, HD, 32 * P);
        assert_eq!(
            s32,
            [PageSpan {
                start: 0,
                end: 4 * P,
                rows: vec![0, 3 * rpp],
            }]
        );

        // Gap = 48 KiB (3 pages: [0, P] and [4P, 5P]) -> split into 2 spans.
        let s48 = coalesce_spans(&[0, 4 * rpp], 0, HD, 32 * P);
        assert_eq!(
            s48,
            [
                PageSpan {
                    start: 0,
                    end: P,
                    rows: vec![0],
                },
                PageSpan {
                    start: 4 * P,
                    end: 5 * P,
                    rows: vec![4 * rpp],
                }
            ]
        );

        // 256 KiB cap splits even when gap <= 32 KiB.
        // Rows at pages 0, 2, 4, ..., 16 -> page 0..15 is 15P <= 256 KiB, adding page 16 would be 17P > 16P.
        let ids: Vec<u32> = (0..9).map(|k| k * 2 * rpp).collect();
        let capped = coalesce_spans(&ids, 0, HD, 32 * P);
        assert_eq!(capped.len(), 2);
        assert_eq!((capped[0].start, capped[0].end), (0, 15 * P));
        assert_eq!(capped[0].rows.len(), 8);
        assert_eq!((capped[1].start, capped[1].end), (16 * P, 17 * P));
        assert_eq!(capped[1].rows, vec![16 * rpp]);
    }

    #[test]
    fn coalesce_unaligned_spans_respects_32k_gap_and_256k_cap() {
        let ranges = vec![
            (100u64, 236u64),
            (100 + 16_000, 100 + 16_136),   // gap ~15.8 KiB -> merge
            (100 + 48_000, 100 + 48_136),   // gap ~31.9 KiB -> merge
            (100 + 90_000, 100 + 90_136),   // gap ~41.9 KiB -> split
            (100 + 350_000, 100 + 350_136), // far -> split
        ];
        let spans = coalesce_unaligned_spans(&ranges);
        assert_eq!(spans.len(), 3);
        assert_eq!(
            spans[0],
            RawSpan {
                start_off: 100,
                end_off: 100 + 48_136,
                lo: 0,
                hi: 3,
            }
        );
        assert_eq!(spans[1].lo, 3);
        assert_eq!(spans[1].hi, 4);
        assert_eq!(spans[2].lo, 4);
        assert_eq!(spans[2].hi, 5);
    }

    #[test]
    fn row_lru_cache_evict_to_zero_and_partial_compact() {
        let mut cache = RowLruCache::new(8, 32);
        for id in 0..8u32 {
            cache.insert(id, &[id as u8; 32]);
        }
        // Touch id=0 and id=1 so they become MRU; tail is id=2.
        assert_eq!(cache.get(0), Some(&[0u8; 32][..]));
        assert_eq!(cache.get(1), Some(&[1u8; 32][..]));

        // Partial eviction down to 3 entries keeps MRU {1, 0, 7}.
        let target = 3 * RowLruCache::entry_bytes(32);
        let _freed = cache.evict_to(target);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.get(1), Some(&[1u8; 32][..]));
        assert_eq!(cache.get(0), Some(&[0u8; 32][..]));
        assert_eq!(cache.get(7), Some(&[7u8; 32][..]));
        assert!(!cache.contains(2));

        // evict_to(0) frees all backing allocations and allows subsequent inserts.
        let freed_all = cache.evict_to(0);
        assert!(freed_all > 0);
        assert!(cache.is_empty());
        assert_eq!(cache.estimated_bytes(), 0);
        cache.insert(42, &[42u8; 32]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(42), Some(&[42u8; 32][..]));
    }

    #[test]
    fn file_identity_guard_catches_in_place_overwrite_and_truncation() {
        let dir = std::env::temp_dir().join(format!(
            "mlx-row-io-guard-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.bin");
        std::fs::write(&path, vec![0xAAu8; 4096]).unwrap();

        let file = File::open(&path).unwrap();
        let guard = FileIdentityGuard::capture(path.clone(), &file).unwrap();
        guard.verify_fd(&file).unwrap();
        guard.verify_fd_and_path(&file).unwrap();

        // In-place truncation changes len -> verify_fd fails fast.
        {
            let mut w = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            w.set_len(2048).unwrap();
            w.write_all(&[0xBBu8; 16]).unwrap();
            w.sync_all().unwrap();
        }
        assert!(
            guard.verify_fd(&file).is_err(),
            "in-place overwrite/truncation must fail verify_fd"
        );

        // Fresh open + atomic rename replacement: old fd still verifies via verify_fd,
        // while verify_fd_and_path catches the path swap.
        let file2 = File::open(&path).unwrap();
        let guard2 = FileIdentityGuard::capture(path.clone(), &file2).unwrap();
        let tmp_path = dir.join("weights.bin.next");
        std::fs::write(&tmp_path, vec![0xCCu8; 2048]).unwrap();
        std::fs::rename(&tmp_path, &path).unwrap();
        guard2.verify_fd(&file2).unwrap();
        assert!(
            guard2.verify_fd_and_path(&file2).is_err(),
            "atomic rename replacement must fail verify_fd_and_path"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
