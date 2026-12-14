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

    /// Return the logical end position of a live 6-gram match for
    /// `[hist[-5..], anchor]` that has at least 2 committed continuation tokens
    /// (`match_end + 1` for `draft1` confirmation and `match_end + 2` for at
    /// least one extra copy token), without inspecting `draft1`.
    fn find_anchor_match_end(&self, anchor: u32, max_extra: usize) -> Option<u64> {
        if max_extra == 0 || self.table.is_empty() || self.logical_len < (NGRAM_LEN - 1) as u64 {
            return None;
        }
        let tail_start = self.logical_len - (NGRAM_LEN as u64 - 1);
        if !self.valid_span(tail_start) {
            return None;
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
            return None;
        }
        let match_end = u64::from(entry - 1);
        // Require the full 6-gram `[match_end - 5 ..= match_end]` AND at least
        // two continuation tokens (`match_end + 1` == `draft1`, plus >=1 extra
        // copy token at `match_end + 2`) to reside strictly inside committed
        // live ring bounds.
        if match_end < (NGRAM_LEN as u64 - 1) || match_end + 2 >= self.logical_len {
            return None;
        }
        let match_start = match_end - (NGRAM_LEN as u64 - 1);
        if !self.valid_span(match_start) {
            return None;
        }
        // Exact 6-gram verification eliminates hash-collision false positives.
        for (k, &want) in query.iter().enumerate() {
            if self.at(match_start + k as u64) != want {
                return None;
            }
        }
        Some(match_end)
    }

    /// O(1) pre-check before step 0: true iff `[hist[-5..], anchor]` has a live
    /// historical 6-gram match with at least 2 committed continuation tokens so
    /// [`Self::extend_from_mtp`] could possibly hit once `draft1` is known.
    #[inline]
    pub fn has_anchor_candidate(&self, anchor: u32, max_extra: usize) -> bool {
        self.find_anchor_match_end(anchor, max_extra).is_some()
    }

    /// Attempt to extend `[anchor, draft1]` with up to `max_extra` historical
    /// continuation tokens when the trailing 6-gram `[hist[-5..], anchor]`
    /// matches an earlier live occurrence in the ring AND the historical token
    /// immediately following that occurrence equals `draft1`.
    pub fn extend_from_mtp(&self, anchor: u32, draft1: u32, max_extra: usize) -> Vec<i32> {
        let Some(match_end) = self.find_anchor_match_end(anchor, max_extra) else {
            return Vec::new();
        };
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
