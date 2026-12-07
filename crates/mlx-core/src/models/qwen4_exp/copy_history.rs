//! Bounded 1.50 MiB 6-gram copy history for Qwen4 greedy inline MTP drafting.
//!
//! Layout per active owner (lazily allocated on first `observe`, 0 bytes when
//! unused):
//! - Ring buffer of the trailing `131_072` (`1 << 17`) committed tokens:
//!   `131_072 * 4 B = 512 KiB`.
//! - Direct-mapped 1-slot 6-gram hash table of `262_144` (`1 << 18`) `u32`
//!   entries (storing `end_pos + 1`, `0` = empty): `262_144 * 4 B = 1,024 KiB`.
//! - Total heap footprint: `1,572,864 B` (`1.50 MiB` exact).
//!
//! On each greedy inline MTP step, after the neural MTP-1 pass predicts
//! `draft1` from `anchor`, [`CopyHistory::extend_from_mtp`] checks whether the
//! trailing 6-gram `[t_{-5}, t_{-4}, t_{-3}, t_{-2}, t_{-1}, anchor]` occurred
//! earlier in the ring AND its exact historical follower equals `draft1`. On a
//! verified 7-token match (`6-gram + draft1`), it appends subsequent tokens
//! from the ring up to an adaptive verify ladder (`4 -> 6 -> 8` total rows)
//! capped by the caller's verify-width budget.

/// Number of tokens retained in the circular history buffer (`128K`).
pub const COPY_HISTORY_RING_CAP: usize = 1 << 17;
const RING_MASK: usize = COPY_HISTORY_RING_CAP - 1;

/// Number of 1-slot entries in the 6-gram direct-mapped lookup table (`256K`).
pub const COPY_HISTORY_TABLE_SLOTS: usize = 1 << 18;
const TABLE_MASK: usize = COPY_HISTORY_TABLE_SLOTS - 1;

/// Exact 1.50 MiB heap footprint once initialized.
pub const COPY_HISTORY_ALLOCATED_BYTES: u64 =
    ((COPY_HISTORY_RING_CAP + COPY_HISTORY_TABLE_SLOTS) * std::mem::size_of::<u32>()) as u64;

const NGRAM_LEN: usize = 6;

/// Mix six token IDs into a table slot in `0..COPY_HISTORY_TABLE_SLOTS`.
#[inline]
fn hash_six_gram(tokens: [u32; NGRAM_LEN]) -> usize {
    let mut h: u64 = 0x517c_c1b7_2722_0a95;
    for tok in tokens {
        h ^= u64::from(tok).wrapping_add(0x9e37_79b9_7f4a_7c15);
        h = h.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    (h as usize) & TABLE_MASK
}

/// Bounded 1.50 MiB 6-gram ring + direct-mapped lookup table for MTP-anchored
/// copy drafting. Only committed tokens are observed; rejected speculative
/// tokens are never written, so no rollback is required.
#[derive(Default, Clone)]
pub struct CopyHistory {
    ring: Vec<u32>,
    table: Vec<u32>,
    logical_len: u64,
    hit_streak: u8,
}

impl CopyHistory {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn logical_len(&self) -> u64 {
        self.logical_len
    }

    /// Exact heap bytes currently owned (`0` before first `observe`,
    /// `1_572_864` = `1.50 MiB` once initialized).
    #[inline]
    pub fn heap_bytes(&self) -> u64 {
        ((self.ring.capacity() + self.table.capacity()) * std::mem::size_of::<u32>()) as u64
    }

    #[inline]
    fn ensure_allocated(&mut self) {
        if self.ring.is_empty() {
            self.ring = vec![0u32; COPY_HISTORY_RING_CAP];
            self.table = vec![0u32; COPY_HISTORY_TABLE_SLOTS];
        }
    }

    #[inline]
    fn at(&self, pos: u64) -> u32 {
        self.ring[(pos as usize) & RING_MASK]
    }

    /// Append committed tokens (prompt or accepted decode tokens).
    ///
    /// For bulk prefills longer than `COPY_HISTORY_RING_CAP` (`128K`), only the
    /// trailing `128K` tokens are written and indexed so a 1M-token prompt runs
    /// in bounded O(128K) time.
    pub fn observe(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        self.ensure_allocated();
        let slice = if tokens.len() >= COPY_HISTORY_RING_CAP {
            let skip = tokens.len() - COPY_HISTORY_RING_CAP;
            self.logical_len = self.logical_len.saturating_add(skip as u64);
            self.table.fill(0);
            &tokens[skip..]
        } else {
            tokens
        };
        for &tok in slice {
            let pos = self.logical_len;
            self.ring[(pos as usize) & RING_MASK] = tok;
            self.logical_len = pos.saturating_add(1);
            // Index the 6-gram ending at `pos` when all 6 positions live inside
            // the current valid ring range (`pos + 1 >= NGRAM_LEN`).
            if self.logical_len >= NGRAM_LEN as u64
                && pos < u32::MAX as u64
                && self.valid_span(pos - (NGRAM_LEN as u64 - 1))
            {
                let start = pos - (NGRAM_LEN as u64 - 1);
                let gram = [
                    self.at(start),
                    self.at(start + 1),
                    self.at(start + 2),
                    self.at(start + 3),
                    self.at(start + 4),
                    tok,
                ];
                self.table[hash_six_gram(gram)] = (pos + 1) as u32;
            }
        }
    }

    /// True if logical position `pos` has not been overwritten by later ring writes.
    #[inline]
    fn valid_span(&self, earliest_pos: u64) -> bool {
        self.logical_len.saturating_sub(earliest_pos) <= COPY_HISTORY_RING_CAP as u64
    }

    /// Maximum verify rows allowed by the adaptive streak ladder:
    /// first hit -> 4 rows (`[anchor, draft1, copy2, copy3]`),
    /// 1 consecutive accepted copy -> 6 rows,
    /// >=2 consecutive accepted copies -> 8 rows (`DRAFT_VERIFY_ROWS`).
    #[inline]
    fn ladder_max_verify_rows(&self) -> usize {
        match self.hit_streak {
            0 => 4,
            1 => 6,
            _ => 8,
        }
    }

    /// Attempt to extend `[anchor, draft1]` with up to `max_extra` historical
    /// continuation tokens when the trailing 6-gram `[hist[-5..], anchor]`
    /// matches an earlier live occurrence in the ring AND the historical token
    /// immediately following that occurrence equals `draft1`.
    pub fn extend_from_mtp(&self, anchor: u32, draft1: u32, max_extra: usize) -> Vec<i32> {
        if max_extra == 0 || self.table.is_empty() || self.logical_len < (NGRAM_LEN - 1) as u64 {
            return Vec::new();
        }
        let tail_start = self.logical_len - (NGRAM_LEN as u64 - 1);
        if !self.valid_span(tail_start) {
            return Vec::new();
        }
        let query = [
            self.at(tail_start),
            self.at(tail_start + 1),
            self.at(tail_start + 2),
            self.at(tail_start + 3),
            self.at(tail_start + 4),
            anchor,
        ];
        let entry = self.table[hash_six_gram(query)];
        if entry == 0 {
            return Vec::new();
        }
        let match_end = u64::from(entry - 1);
        // Require the full 6-gram `[match_end - 5 ..= match_end]` AND at least
        // two continuation tokens (`match_end + 1` == `draft1`, plus >=1 extra
        // copy token at `match_end + 2`) to reside strictly inside committed
        // live ring bounds.
        if match_end < (NGRAM_LEN as u64 - 1) || match_end + 2 >= self.logical_len {
            return Vec::new();
        }
        let match_start = match_end - (NGRAM_LEN as u64 - 1);
        if !self.valid_span(match_start) {
            return Vec::new();
        }
        // Exact 6-gram verification eliminates hash-collision false positives.
        for (k, &want) in query.iter().enumerate() {
            if self.at(match_start + k as u64) != want {
                return Vec::new();
            }
        }
        // MTP-1 anchor confirmation: historical follower must agree with neural `draft1`.
        if self.at(match_end + 1) != draft1 {
            return Vec::new();
        }
        // `[anchor, draft1]` already occupy 2 verify rows; extend up to the
        // adaptive ladder ceiling and caller's `max_extra` cap.
        let ladder_extra = self.ladder_max_verify_rows().saturating_sub(2);
        let limit = max_extra.min(ladder_extra);
        let mut extra = Vec::with_capacity(limit);
        for j in 0..limit {
            let next_pos = match_end + 2 + j as u64;
            if next_pos >= self.logical_len {
                break;
            }
            let tok = self.at(next_pos);
            if tok > i32::MAX as u32 {
                break;
            }
            extra.push(tok as i32);
        }
        extra
    }

    /// Record the verification outcome of a cycle that appended `proposed_extra`
    /// copy tokens beyond `[anchor, draft1]`. `kept_rows >= 3` means at least
    /// one copy token was accepted by the target verifier.
    pub fn note_verify_result(&mut self, proposed_extra: usize, kept_rows: usize) {
        if proposed_extra == 0 {
            return;
        }
        if kept_rows >= 3 {
            self.hit_streak = self.hit_streak.saturating_add(1).min(4);
        } else {
            self.hit_streak = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_history_heap_budget_is_exact_1_5_mib() {
        let mut hist = CopyHistory::new();
        assert_eq!(
            hist.heap_bytes(),
            0,
            "uninitialized CopyHistory must use 0 B"
        );
        hist.observe(&[1, 2, 3]);
        assert_eq!(
            hist.heap_bytes(),
            COPY_HISTORY_ALLOCATED_BYTES,
            "initialized CopyHistory must stay exactly 1.50 MiB"
        );
        assert_eq!(COPY_HISTORY_ALLOCATED_BYTES, 1_572_864);
    }

    #[test]
    fn copy_history_mtp_anchored_match_ladder_and_mismatch() {
        let mut hist = CopyHistory::new();
        // Earlier span: [10, 11, 12, 13, 14, 15] followed by [20, 21, 22, 23, 24, 25, 26, 27].
        hist.observe(&[
            1, 2, 3, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27, 99, 98, 97, 10, 11,
            12, 13, 14,
        ]);
        // Wrong neural draft1 (21 != 20) must reject the copy extension.
        assert!(hist.extend_from_mtp(15, 21, 6).is_empty());
        // Exact 6-gram + draft1==20 match starts on ladder rung 0 -> max 4 rows (+2 extra).
        assert_eq!(hist.extend_from_mtp(15, 20, 6), vec![21, 22]);
        // Accepted copy advances ladder rung 1 -> max 6 rows (+4 extra).
        hist.note_verify_result(2, 4);
        assert_eq!(hist.extend_from_mtp(15, 20, 6), vec![21, 22, 23, 24]);
        // Second accepted copy advances ladder rung 2 -> max 8 rows (+6 extra).
        hist.note_verify_result(4, 5);
        assert_eq!(
            hist.extend_from_mtp(15, 20, 6),
            vec![21, 22, 23, 24, 25, 26]
        );
        // Caller `max_extra` strictly bounds output (e.g., W=4 lane cap).
        assert_eq!(hist.extend_from_mtp(15, 20, 2), vec![21, 22]);
        // Rejection (`kept_rows < 3`) resets streak back to rung 0 (+2 extra).
        hist.note_verify_result(6, 2);
        assert_eq!(hist.extend_from_mtp(15, 20, 6), vec![21, 22]);
    }

    #[test]
    fn copy_history_ring_wraparound_evicts_stale_entries_safely() {
        let mut hist = CopyHistory::new();
        // Record a distinct 6-gram at the start of the ring.
        hist.observe(&[
            700_001, 700_002, 700_003, 700_004, 700_005, 700_006, 800_001, 800_002, 800_003,
        ]);
        // Push an entire ring capacity of unique filler tokens so the early 6-gram is overwritten.
        let filler: Vec<u32> = (1..=(COPY_HISTORY_RING_CAP as u32)).collect();
        hist.observe(&filler);
        hist.observe(&[700_001, 700_002, 700_003, 700_004, 700_005]);
        assert!(
            hist.extend_from_mtp(700_006, 800_001, 6).is_empty(),
            "evicted ring entries must never produce false-positive matches"
        );
        assert_eq!(hist.heap_bytes(), COPY_HISTORY_ALLOCATED_BYTES);
    }

    #[test]
    fn copy_history_bulk_observe_exceeding_ring_keeps_trailing_window() {
        let mut hist = CopyHistory::new();
        let total = COPY_HISTORY_RING_CAP + 500;
        let mut prompt: Vec<u32> = (0..total as u32).map(|i| 10_000 + i).collect();
        // Put a matching span well inside the trailing 128K window.
        let anchor_pos = total - 200;
        prompt[anchor_pos..anchor_pos + 10]
            .copy_from_slice(&[50, 51, 52, 53, 54, 55, 60, 61, 62, 63]);
        prompt[total - 5..total].copy_from_slice(&[50, 51, 52, 53, 54]);
        hist.observe(&prompt);
        assert_eq!(hist.logical_len(), total as u64);
        assert_eq!(hist.extend_from_mtp(55, 60, 6), vec![61, 62]);
        assert_eq!(hist.heap_bytes(), COPY_HISTORY_ALLOCATED_BYTES);
    }
}
