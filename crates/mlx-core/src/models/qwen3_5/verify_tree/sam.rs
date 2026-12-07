// ---------------------------------------------------------------------------
// Suffix-Automaton Prompt Lookup (Splash `LookupProposals.{hpp,cpp}`)
// ---------------------------------------------------------------------------

/// Match metadata reported by [`LookupIndex::match_info`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LookupMatchInfo {
    /// Length of the matched suffix (`0` if no match, else `MIN_MATCH..=MAX_MATCH`).
    pub match_len: usize,
    /// Zero-based token index of the earlier occurrence's last token (`0` if no match).
    pub match_end: usize,
    /// Number of recorded tokens strictly after `match_end` available as proposals.
    pub available_after_match: usize,
}

#[derive(Clone, Copy, Debug)]
struct SamState {
    length: u32,
    link: u32,
    edges: u32,
    recent: u32,
}

#[derive(Clone, Copy, Debug)]
struct SamEdge {
    from: u32,
    token: u32,
    to: u32,
    next: u32,
}

/// Online suffix automaton over a request's token history (prompt + emitted
/// tokens, ending at the current anchor).
///
/// Finds the most recent earlier occurrence of the longest suffix of length in
/// `[MIN_MATCH, MAX_MATCH]` in amortized O(1) per token (bounded walk of at
/// most `MAX_MATCH` states even on long runs of one repeated token).
#[derive(Clone, Debug)]
pub(crate) struct LookupIndex {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    edges: Vec<SamEdge>,
    /// Open-addressed hash table keyed by `(from, token)`, storing `edge_idx + 1`
    /// (`0` = empty), kept at <= 50% load factor.
    slots: Vec<u32>,
    last: u32,
    capped: u32,
    match_len: usize,
    match_end: usize,
    /// Logical count of tokens appended since `new()` / `reset()`, monotonic
    /// across sliding-window compactions so `sync_history` tracks exact stream
    /// progress without re-ingesting compacted prefixes.
    total_len: usize,
    /// Maximum trailing tokens retained across compactions (`MAX_WINDOW_TOKENS`).
    max_window: usize,
}

impl Default for LookupIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupIndex {
    /// Minimum suffix length required to propose lookup continuations.
    pub(crate) const MIN_MATCH: usize = 3;
    /// Maximum tracked suffix length (bounds per-token walk on repeated tokens).
    pub(crate) const MAX_MATCH: usize = 64;
    /// Maximum trailing context window retained by the SAM (`128K` tokens),
    /// bounding heap residency to ~16-25 MiB/lane even at 1M context.
    pub(crate) const MAX_WINDOW_TOKENS: usize = 131_072;

    const INITIAL_SLOTS: usize = 1024;
    const NONE: u32 = u32::MAX;

    pub(crate) fn new() -> Self {
        Self::with_max_window_inner(Self::MAX_WINDOW_TOKENS)
    }

    #[cfg(test)]
    pub(crate) fn with_max_window(max_window: usize) -> Self {
        Self::with_max_window_inner(max_window.max(Self::MIN_MATCH + 1))
    }

    fn with_max_window_inner(max_window: usize) -> Self {
        Self {
            tokens: Vec::new(),
            states: Vec::new(),
            edges: Vec::new(),
            slots: Vec::new(),
            last: 0,
            capped: 0,
            match_len: 0,
            match_end: 0,
            total_len: 0,
            max_window,
        }
    }

    /// Compaction threshold (`1.5 * max_window`): compact back to trailing
    /// `max_window` tokens once `tokens.len()` exceeds this bound so rebuilds
    /// amortize to O(1) per token while capping peak heap strictly.
    #[inline]
    fn rebuild_threshold(&self) -> usize {
        self.max_window.saturating_add((self.max_window / 2).max(1))
    }

    /// Total heap allocation capacity (in bytes) currently retained by this index.
    pub(crate) fn heap_bytes(&self) -> u64 {
        (self.tokens.capacity() as u64)
            .saturating_mul(std::mem::size_of::<u32>() as u64)
            .saturating_add(
                (self.states.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<SamState>() as u64),
            )
            .saturating_add(
                (self.edges.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<SamEdge>() as u64),
            )
            .saturating_add(
                (self.slots.capacity() as u64).saturating_mul(std::mem::size_of::<u32>() as u64),
            )
    }

    /// Clear all indexed tokens and automaton states, keeping backing allocations
    /// bounded at the initial hash table size.
    pub(crate) fn reset(&mut self) {
        self.tokens = Vec::new();
        self.states = vec![SamState {
            length: 0,
            link: Self::NONE,
            edges: Self::NONE,
            recent: 0,
        }];
        self.edges = Vec::new();
        self.slots = vec![0; Self::INITIAL_SLOTS];
        self.last = 0;
        self.capped = 0;
        self.match_len = 0;
        self.match_end = 0;
        self.total_len = 0;
    }

    pub(crate) fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Logical number of tokens observed since `new()` / `reset()`, including
    /// tokens evicted by sliding-window compactions.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn total_len(&self) -> usize {
        self.total_len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Synchronize this index with a request's full logical `history`,
    /// resetting on divergence (truncation or different prefix tail) and
    /// appending only the unseen suffix (compacted to trailing `max_window`).
    pub(crate) fn sync_history(&mut self, history: &[u32]) {
        let synced = self.total_len;
        let diverged = synced > history.len()
            || (synced > 0 && self.tokens.last().copied() != Some(history[synced - 1]));
        if diverged {
            self.reset();
        }
        let synced = self.total_len;
        if synced < history.len() {
            self.append(&history[synced..]);
        }
    }

    /// Synchronize this index with `history ++ [anchor]` while preserving O(1)
    /// steady-state behavior across sliding-window compactions past
    /// [`Self::MAX_WINDOW_TOKENS`].
    pub(crate) fn sync_history_with_anchor(&mut self, history: &[u32], anchor: u32) {
        let expected_len = history.len().saturating_add(1);
        let exact_match = self.total_len() == expected_len
            && self.tokens.last().copied() == Some(anchor)
            && (history.is_empty()
                || (self.tokens.len() >= 2
                    && self.tokens[self.tokens.len() - 2] == history[history.len() - 1]
                    && self
                        .total_len()
                        .checked_sub(self.tokens.len())
                        .and_then(|start| history.get(start))
                        .copied()
                        == self.tokens.first().copied()));
        if exact_match {
            return;
        }
        self.sync_history(history);
        self.append(&[anchor]);
    }

    /// Rebuild the automaton from `tail` (`tail.len() <= self.max_window`) and
    /// restore logical stream length `new_total`, releasing any oversized
    /// allocations from before compaction.
    fn rebuild_from_tail(&mut self, tail: &[u32], new_total: usize) {
        self.tokens = Vec::with_capacity(tail.len());
        self.states = Vec::with_capacity(tail.len().saturating_mul(2).saturating_add(1));
        self.states.push(SamState {
            length: 0,
            link: Self::NONE,
            edges: Self::NONE,
            recent: 0,
        });
        self.edges = Vec::with_capacity(tail.len().saturating_mul(2));
        let slot_cap = (tail.len().saturating_mul(4))
            .next_power_of_two()
            .max(Self::INITIAL_SLOTS);
        self.slots = vec![0; slot_cap];
        self.last = 0;
        self.capped = 0;
        self.match_len = 0;
        self.match_end = 0;
        for &token in tail {
            self.push_unchecked(token);
        }
        self.total_len = new_total;
    }

    pub(crate) fn append(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let new_total = self.total_len.saturating_add(tokens.len());
        // Bulk prefill longer than `max_window`: skip indexing evicted prefix
        // tokens entirely and build the SAM directly over the trailing window.
        if tokens.len() >= self.max_window {
            let tail = &tokens[tokens.len() - self.max_window..];
            self.rebuild_from_tail(tail, new_total);
            return;
        }
        if self.tokens.len().saturating_add(tokens.len()) > self.rebuild_threshold() {
            let keep_old = self.max_window.saturating_sub(tokens.len());
            let old_start = self.tokens.len().saturating_sub(keep_old);
            let mut tail = Vec::with_capacity(self.tokens.len() - old_start + tokens.len());
            tail.extend_from_slice(&self.tokens[old_start..]);
            tail.extend_from_slice(tokens);
            self.rebuild_from_tail(&tail, new_total);
            return;
        }
        self.tokens.reserve(tokens.len());
        for &token in tokens {
            self.push_unchecked(token);
        }
        self.total_len = new_total;
    }

    pub(crate) fn push(&mut self, token: u32) {
        if self.tokens.len() >= self.rebuild_threshold() {
            let keep_old = self.max_window.saturating_sub(1);
            let old_start = self.tokens.len().saturating_sub(keep_old);
            let mut tail = Vec::with_capacity(self.tokens.len() - old_start + 1);
            tail.extend_from_slice(&self.tokens[old_start..]);
            tail.push(token);
            let new_total = self.total_len.saturating_add(1);
            self.rebuild_from_tail(&tail, new_total);
            return;
        }
        self.push_unchecked(token);
        self.total_len = self.total_len.saturating_add(1);
    }

    fn push_unchecked(&mut self, token: u32) {
        if self.states.is_empty() {
            self.states.push(SamState {
                length: 0,
                link: Self::NONE,
                edges: Self::NONE,
                recent: 0,
            });
        }
        if self.slots.is_empty() {
            self.slots.resize(Self::INITIAL_SLOTS, 0);
        }
        let position = self.tokens.len() as u32;
        self.tokens.push(token);

        let current = self.states.len() as u32;
        let next_len = self.states[self.last as usize].length + 1;
        self.states.push(SamState {
            length: next_len,
            link: 0,
            edges: Self::NONE,
            recent: position,
        });

        let mut state = self.last;
        while state != Self::NONE && self.find(state, token) == Self::NONE {
            self.connect(state, token, current);
            state = self.states[state as usize].link;
        }

        if state != Self::NONE {
            let edge_idx = self.find(state, token);
            let next = self.edges[edge_idx as usize].to;
            if self.states[state as usize].length + 1 == self.states[next as usize].length {
                self.states[current as usize].link = next;
            } else {
                let clone = self.states.len() as u32;
                let clone_state = SamState {
                    length: self.states[state as usize].length + 1,
                    link: self.states[next as usize].link,
                    edges: Self::NONE,
                    recent: self.states[next as usize].recent,
                };
                self.states.push(clone_state);

                let mut edge = self.states[next as usize].edges;
                while edge != Self::NONE {
                    let e = self.edges[edge as usize];
                    self.connect(clone, e.token, e.to);
                    edge = e.next;
                }

                while state != Self::NONE {
                    let e_idx = self.find(state, token);
                    if e_idx == Self::NONE || self.edges[e_idx as usize].to != next {
                        break;
                    }
                    self.edges[e_idx as usize].to = clone;
                    state = self.states[state as usize].link;
                }

                self.states[next as usize].link = clone;
                self.states[current as usize].link = clone;
            }
        }
        self.last = current;

        // Track the state for the last `min(len, MAX_MATCH)` tokens.
        if (position as usize) < Self::MAX_MATCH {
            self.capped = current;
        } else {
            let mut held = self.capped;
            while self.states[held as usize].link != Self::NONE
                && self.states[self.states[held as usize].link as usize].length
                    >= Self::MAX_MATCH as u32
            {
                held = self.states[held as usize].link;
            }
            if self.states[held as usize].link != Self::NONE
                && self.states[self.states[held as usize].link as usize].length
                    == (Self::MAX_MATCH as u32 - 1)
            {
                held = self.states[held as usize].link;
            }
            let e_idx = self.find(held, token);
            debug_assert_ne!(e_idx, Self::NONE);
            self.capped = self.edges[e_idx as usize].to;
        }

        // Longest repeated suffix ending at `position`: `current`'s suffix link
        // (or `capped` when that suffix exceeds `MAX_MATCH`). Neither class's
        // `recent` has been updated to `position` yet.
        let repeated = self.states[current as usize].link;
        let rep_len = self.states[repeated as usize].length as usize;
        if rep_len < Self::MIN_MATCH {
            self.match_len = 0;
            self.match_end = 0;
        } else {
            let src = if rep_len > Self::MAX_MATCH {
                self.capped
            } else {
                repeated
            };
            self.match_len = rep_len.min(Self::MAX_MATCH);
            self.match_end = self.states[src as usize].recent as usize;
        }

        // Update `recent` on every suffix class in `[MIN_MATCH, MAX_MATCH]`.
        let mut s = self.capped;
        while s != Self::NONE && (self.states[s as usize].length as usize) >= Self::MIN_MATCH {
            self.states[s as usize].recent = position;
            s = self.states[s as usize].link;
        }
    }

    pub(crate) fn match_info(&self) -> LookupMatchInfo {
        if self.match_len == 0 {
            return LookupMatchInfo::default();
        }
        let begin = self.match_end.saturating_add(1);
        LookupMatchInfo {
            match_len: self.match_len,
            match_end: self.match_end,
            available_after_match: self.tokens.len().saturating_sub(begin),
        }
    }

    /// Borrow up to `max_count` predicted continuation tokens following the
    /// matched earlier occurrence. Empty when no match exists.
    pub(crate) fn proposal_slice(&self, max_count: usize) -> &[u32] {
        if self.match_len == 0 || max_count == 0 {
            return &[];
        }
        let begin = self.match_end.saturating_add(1);
        if begin >= self.tokens.len() {
            return &[];
        }
        let take = max_count.min(self.tokens.len() - begin);
        &self.tokens[begin..begin + take]
    }

    /// Up to `max_count` predicted continuation tokens following the current suffix.
    pub(crate) fn proposals(&self, max_count: usize) -> Vec<u32> {
        self.proposal_slice(max_count).to_vec()
    }

    #[inline]
    fn slot_hash(from: u32, token: u32) -> u64 {
        let mut key = (u64::from(from) << 32) | u64::from(token);
        key = (key ^ (key >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        key = (key ^ (key >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        key ^ (key >> 31)
    }

    #[inline]
    fn find(&self, state: u32, token: u32) -> u32 {
        let mask = self.slots.len() - 1;
        let mut slot = (Self::slot_hash(state, token) as usize) & mask;
        loop {
            let entry = self.slots[slot];
            if entry == 0 {
                return Self::NONE;
            }
            let edge = self.edges[(entry - 1) as usize];
            if edge.from == state && edge.token == token {
                return entry - 1;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn place(&mut self, edge_idx: u32) {
        let mask = self.slots.len() - 1;
        let edge = self.edges[edge_idx as usize];
        let mut slot = (Self::slot_hash(edge.from, edge.token) as usize) & mask;
        while self.slots[slot] != 0 {
            slot = (slot + 1) & mask;
        }
        self.slots[slot] = edge_idx + 1;
    }

    fn connect(&mut self, from: u32, token: u32, to: u32) {
        let edge_idx = self.edges.len() as u32;
        let prev_head = self.states[from as usize].edges;
        self.edges.push(SamEdge {
            from,
            token,
            to,
            next: prev_head,
        });
        self.states[from as usize].edges = edge_idx;
        if 2 * self.edges.len() > self.slots.len() {
            let new_len = self.slots.len() * 2;
            self.slots.clear();
            self.slots.resize(new_len, 0);
            for idx in 0..self.edges.len() as u32 {
                self.place(idx);
            }
        } else {
            self.place(edge_idx);
        }
    }
}

/// How a lookup proposal compares with the draft's top-K candidates at its depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum LookupAgreement {
    /// Matches the draft's most likely candidate at this depth.
    Top = 0,
    /// Appears among the draft's other top-K candidates at this depth.
    Candidate = 1,
    /// Absent from the draft's top-K candidates at this depth.
    Absent = 2,
    /// Draft has no proposal at this depth (e.g. depth >= `DRAFT_SLOTS`) or did not run.
    Unknown = 3,
}

/// Outcome of a lookup chain verified in one decode cycle, fed to
/// [`LookupAcceptance::observe`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LookupOutcome {
    /// Agreement of each lookup chain token that was verified, in depth order.
    pub verified: Vec<LookupAgreement>,
    /// Number of verified lookup tokens accepted before the first rejection.
    pub accepted: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct AcceptanceCount {
    accepted: f64,
    labels: f64,
}

/// Conditional acceptance probability estimator for lookup-chain tokens,
/// combining Splash's trace-fitted prior table with exponentially decayed
/// online counts (greedy and sampled lanes tracked separately).
#[derive(Clone, Debug)]
pub(crate) struct LookupAcceptance {
    counts: [[[[AcceptanceCount; Self::AGREEMENTS]; Self::DEPTH_BUCKETS]; Self::LENGTH_BUCKETS]; 2],
}

impl Default for LookupAcceptance {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupAcceptance {
    pub(crate) const LENGTH_BUCKETS: usize = 6;
    pub(crate) const DEPTH_BUCKETS: usize = 6;
    pub(crate) const AGREEMENTS: usize = 4;
    pub(crate) const PRIOR_LABELS: f64 = 4.0;
    pub(crate) const HALF_LIFE: f64 = 4096.0;

    /// Splash `LookupAcceptance::kPrior` (`[length_bucket][depth_bucket][agreement]`),
    /// fitted on 161,360 greedy decode labels across Qwen3.8-27B and Qwen3.6-35B-A3B.
    pub(crate) const PRIOR: [[[f32; Self::AGREEMENTS]; Self::DEPTH_BUCKETS]; Self::LENGTH_BUCKETS] = [
        // length = 3
        [
            [0.966, 0.214, 0.125, 0.648],
            [0.973, 0.307, 0.232, 0.709],
            [0.980, 0.516, 0.559, 0.787],
            [0.979, 0.652, 0.732, 0.830],
            [0.973, 0.569, 0.551, 0.856],
            [0.979, 0.634, 0.617, 0.911],
        ],
        // length = 4..=7
        [
            [0.975, 0.249, 0.153, 0.749],
            [0.980, 0.349, 0.276, 0.798],
            [0.985, 0.564, 0.614, 0.857],
            [0.984, 0.694, 0.775, 0.888],
            [0.980, 0.616, 0.607, 0.906],
            [0.984, 0.678, 0.670, 0.943],
        ],
        // length = 8..=15
        [
            [0.981, 0.307, 0.163, 0.812],
            [0.985, 0.419, 0.292, 0.851],
            [0.989, 0.634, 0.633, 0.897],
            [0.988, 0.753, 0.789, 0.920],
            [0.985, 0.682, 0.626, 0.933],
            [0.989, 0.738, 0.688, 0.960],
        ],
        // length = 16..=31
        [
            [0.987, 0.327, 0.220, 0.867],
            [0.990, 0.441, 0.374, 0.896],
            [0.992, 0.655, 0.714, 0.929],
            [0.992, 0.770, 0.844, 0.946],
            [0.990, 0.702, 0.708, 0.955],
            [0.992, 0.756, 0.761, 0.973],
        ],
        // length = 32..=63
        [
            [0.995, 0.648, 0.439, 0.935],
            [0.996, 0.750, 0.624, 0.950],
            [0.997, 0.878, 0.874, 0.967],
            [0.997, 0.927, 0.937, 0.975],
            [0.996, 0.899, 0.871, 0.979],
            [0.997, 0.921, 0.898, 0.988],
        ],
        // length >= 64
        [
            [0.999, 0.955, 0.859, 0.993],
            [1.000, 0.972, 0.928, 0.995],
            [1.000, 0.988, 0.982, 0.997],
            [1.000, 0.993, 0.992, 0.997],
            [1.000, 0.990, 0.981, 0.998],
            [1.000, 0.993, 0.986, 0.999],
        ],
    ];

    pub(crate) fn new() -> Self {
        Self {
            counts: [[[[AcceptanceCount::default(); Self::AGREEMENTS]; Self::DEPTH_BUCKETS];
                Self::LENGTH_BUCKETS]; 2],
        }
    }

    /// Bucket index for match length (`3`, `4..=7`, `8..=15`, `16..=31`, `32..=63`, `>=64`).
    #[inline]
    pub(crate) fn length_bucket(length: usize) -> usize {
        debug_assert!(length >= LookupIndex::MIN_MATCH);
        let bit_width = (usize::BITS - length.leading_zeros()) as usize;
        bit_width.saturating_sub(2).min(Self::LENGTH_BUCKETS - 1)
    }

    /// Bucket index for 0-based proposal depth (`0`, `1`, `2..=3`, `4..=7`, `8..=15`, `>=16`).
    #[inline]
    pub(crate) fn depth_bucket(depth: usize) -> usize {
        let bit_width = (usize::BITS - depth.leading_zeros()) as usize;
        bit_width.min(Self::DEPTH_BUCKETS - 1)
    }

    /// Estimated conditional acceptance rate for a lookup token at 0-based
    /// `depth` past the anchor, copied from a match of `match_len` tokens.
    pub(crate) fn rate(
        &self,
        samples: bool,
        match_len: usize,
        depth: usize,
        agreement: LookupAgreement,
    ) -> f32 {
        if match_len < LookupIndex::MIN_MATCH {
            return 0.0;
        }
        let l = Self::length_bucket(match_len);
        let d = Self::depth_bucket(depth);
        let a = agreement as usize;
        let c = self.counts[usize::from(samples)][l][d][a];
        ((c.accepted + Self::PRIOR_LABELS * f64::from(Self::PRIOR[l][d][a]))
            / (c.labels + Self::PRIOR_LABELS)) as f32
    }

    /// Update decayed online counts from one verified lookup chain outcome.
    pub(crate) fn observe(
        &mut self,
        samples: bool,
        match_len: usize,
        verified: &[LookupAgreement],
        accepted: usize,
    ) {
        if match_len < LookupIndex::MIN_MATCH || verified.is_empty() {
            return;
        }
        let accepted = accepted.min(verified.len());
        let labels = (accepted + 1).min(verified.len());
        let decay = (-(labels as f64) / Self::HALF_LIFE).exp2();
        let lane = &mut self.counts[usize::from(samples)];
        for depths in lane.iter_mut() {
            for agreements in depths.iter_mut() {
                for c in agreements.iter_mut() {
                    c.accepted *= decay;
                    c.labels *= decay;
                }
            }
        }
        let l = Self::length_bucket(match_len);
        for (depth, &agreement) in verified.iter().take(labels).enumerate() {
            let cells = &mut lane[l][Self::depth_bucket(depth)];
            let y = if depth < accepted { 1.0 } else { 0.0 };
            cells[agreement as usize].accepted += y;
            cells[agreement as usize].labels += 1.0;
            if agreement != LookupAgreement::Unknown {
                cells[LookupAgreement::Unknown as usize].accepted += y;
                cells[LookupAgreement::Unknown as usize].labels += 1.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LookupIndex;

    #[test]
    fn sync_history_with_anchor_steady_state_past_compaction_does_not_rebuild() {
        // 1. Small-window compaction stress (threshold = 96 -> 64).
        let mut small = LookupIndex::with_max_window(64);
        let mut hist: Vec<u32> = (100u32..300u32).collect(); // 200 tokens (> 1.5 * 64)
        let mut anchor = 300u32;
        small.sync_history_with_anchor(&hist, anchor);
        assert_eq!(small.total_len(), 201);
        assert_eq!(small.len(), 65); // 64 from compacted history + 1 anchor

        // Repeated steady-state call must be a no-op (no reset/reallocation).
        let ptr_before = small.tokens().as_ptr();
        let len_before = small.len();
        small.sync_history_with_anchor(&hist, anchor);
        assert_eq!(small.total_len(), 201);
        assert_eq!(small.len(), len_before);
        assert_eq!(small.tokens().as_ptr(), ptr_before);

        // Steady-state decode steps where `append` already ingested emitted
        // tokens (including the new anchor) must also be O(1) no-ops.
        for step in 0..10u32 {
            hist.push(anchor);
            let next_anchor = 301 + step;
            small.append(&[next_anchor]);
            anchor = next_anchor;
            let len_before_sync = small.len();
            let ptr_before_sync = small.tokens().as_ptr();
            small.sync_history_with_anchor(&hist, anchor);
            assert_eq!(small.total_len(), hist.len() + 1);
            assert_eq!(small.len(), len_before_sync);
            assert_eq!(small.tokens().as_ptr(), ptr_before_sync);
        }

        // Incremental catch-up when `observe_emitted_tokens` was skipped must
        // append only the delta (not reset back to max_window).
        hist.push(anchor);
        hist.push(400);
        hist.push(401);
        anchor = 402;
        let len_before_catchup = small.len();
        small.sync_history_with_anchor(&hist, anchor);
        assert_eq!(small.total_len(), hist.len() + 1);
        assert_eq!(small.len(), len_before_catchup + 3);

        // Divergence (different sequence / truncation) resets cleanly.
        let fresh_hist = vec![10, 11, 12, 77, 10, 11];
        small.sync_history_with_anchor(&fresh_hist, 12);
        assert_eq!(small.total_len(), 7);
        assert_eq!(small.len(), 7);
        assert_eq!(small.proposals(1), vec![77]);

        // 2. Full production `MAX_WINDOW_TOKENS` (131_072) past compaction
        //    (> 196_608 tokens): steady-state and 1-step updates must not reset.
        let mut full = LookupIndex::new();
        let long_len = LookupIndex::MAX_WINDOW_TOKENS + (LookupIndex::MAX_WINDOW_TOKENS / 2) + 4096;
        assert!(long_len > 196_608);
        let mut long_hist: Vec<u32> = (0..long_len as u32)
            .map(|i| i.wrapping_mul(2654435761) & 0xFFFF)
            .collect();
        // Embed a distinct repeating motif inside the trailing window.
        let motif = [900_001u32, 900_002, 900_003, 900_004, 900_005];
        long_hist[long_len - 1024..long_len - 1019].copy_from_slice(&motif);
        long_hist[long_len - 2..long_len].copy_from_slice(&motif[..2]);
        let long_anchor = motif[2];

        full.sync_history_with_anchor(&long_hist, long_anchor);
        assert_eq!(full.total_len(), long_len + 1);
        assert_eq!(full.len(), LookupIndex::MAX_WINDOW_TOKENS + 1);
        assert_eq!(full.proposals(2), vec![900_004, 900_005]);

        // Steady-state re-entry past 196K must not reset or rebuild.
        let full_ptr = full.tokens().as_ptr();
        let full_len = full.len();
        full.sync_history_with_anchor(&long_hist, long_anchor);
        assert_eq!(full.total_len(), long_len + 1);
        assert_eq!(full.len(), full_len);
        assert_eq!(full.tokens().as_ptr(), full_ptr);

        // Next decode step past 196K appends only 1 token (no rebuild to 131_072).
        long_hist.push(long_anchor);
        let next_anchor = motif[3];
        full.sync_history_with_anchor(&long_hist, next_anchor);
        assert_eq!(full.total_len(), long_len + 2);
        assert_eq!(full.len(), full_len + 1);
        assert_eq!(full.proposals(1), vec![900_005]);
    }
}
