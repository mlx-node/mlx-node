//! Multi-turn BPE re-tokenization drift prevention (`TurnTokenHistory`).
//!
//! During autoregressive/speculative generation, models frequently emit split
//! BPE pairs (for example `['不', '可']` or `['.', '\n\n']`) whose
//! concatenation re-encodes into a single merged token (`['不可']` or
//! `['.\n\n']`) when Turn 2 re-renders the plain-text conversation from
//! scratch (`TurnKind::Start`). That single merged token invalidates every KV
//! block hash and saved recurrent/conv state after the merge point, forcing a
//! cold re-prefill of the entire prior reply.
//!
//! `TurnTokenHistory` keeps a small, bounded, `cache_salt`-isolated LRU of
//! completed turns on [`Qwen3Tokenizer`]:
//!
//! - **Jinja templates** (`Qwen3/3.5/3.8`, `Qwen4`, `Hy4`, `Gemma4`, `K2`,
//!   `NemotronH`, `LFM2`, `MuseGlimmer`, `DeepSeek-V4.1`): stashes each
//!   rendered prompt `S_1` on render, pairs it with the completed reply
//!   `G_body` (decoded via `DecodeStream(false)` for exact per-token UTF-8
//!   offsets and clean-split boundaries), and on Turn 2+ splices
//!   `entry.tokens[..k] ++ encode(S_2[split_byte..])` with seam-safety guards
//!   (combining marks, added-token straddling, and Metaspace/SentencePiece
//!   leading-space protection). Returns both spliced token IDs and exact
//!   spliced byte offsets so static-prefix breakpoints stay aligned.
//! - **Inkling2 native wire renderer**: records completed `P_1 ++ G_body`
//!   sequences keyed by `cache_salt`, and during assistant block emission
//!   recovers exact prior non-special token spans (never emitting added/special
//!   tokens inside literal payloads, preserving Inkling2's injection-safety
//!   invariant).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use napi::bindgen_prelude::Result;
use sha2::{Digest, Sha256};
use tokenizers::{NormalizedString, Normalizer as _, OffsetReferential, OffsetType, Tokenizer};

use super::prefix_breakpoints::longest_common_utf8_prefix_bytes;
use super::{Qwen3Tokenizer, encode_literal_text_encoding};

/// Maximum completed Jinja turn entries retained per tokenizer instance.
const MAX_JINJA_ENTRIES: usize = 64;
/// Maximum completed Inkling2 turn entries retained per tokenizer instance.
pub(crate) const MAX_INKLING2_ENTRIES: usize = 64;
/// Maximum lazy adopted Jinja entries retained per tokenizer instance.
pub(crate) const MAX_SEEDED_JINJA_ENTRIES: usize = 64;
/// Maximum unpinned transient pending rendered Jinja prompts (render-to-admit
/// handoff and direct non-admitted callers).
const MAX_PENDING_PROMPTS: usize = 64;
/// Total approximate heap byte budget for completed turn history entries
/// (`jinja_entries` + `inkling2_entries`), isolated from in-flight active turns.
const MAX_HISTORY_BYTES: usize = 16 * 1024 * 1024;
/// Total approximate heap byte budget for lazy adopted Jinja entries.
const MAX_SEEDED_JINJA_BYTES: usize = 8 * 1024 * 1024;
/// Total approximate heap byte budget for unpinned transient pending prompts.
const MAX_PENDING_BYTES: usize = 8 * 1024 * 1024;
/// Total approximate heap byte budget for active in-flight pinned turns.
const MAX_ACTIVE_PINNED_BYTES: usize = 64 * 1024 * 1024;
/// Prefix byte length hashed for O(1) Jinja candidate prefiltering.
const HEADER_HASH_BYTES: usize = 64;
/// Maximum prefix tokens decoded at seed time to compute an adopted entry's
/// `header_hash`.
const MAX_SEEDED_HEADER_PREFIX_TOKENS: usize = 4096;
/// Bounded retry cap for seam safety backoff before failing open to full encode.
const MAX_SEAM_RETRIES: usize = 8;

/// Lookup key for a rendered prompt awaiting turn completion:
/// `(prompt_hash, cache_salt, prompt_ids_len, text_hash)`.
///
/// Including `text_hash` ensures concurrent same-salt renders whose prompts
/// normalize to identical token IDs (e.g. NFC `"Café"` vs NFD `"Cafe\u{0301}"`)
/// keep independent active pins and never clobber each other's raw text.
type PendingKey = (u64, u64, usize, u64);

/// Refcounted active-turn slot protecting an in-flight turn's prompt metadata
/// from eviction by concurrent renders until completion or cancellation.
#[derive(Debug)]
struct ActivePromptSlot {
    refcount: usize,
    entry: Arc<PendingRenderedPrompt>,
}

/// RAII pin held by an admitted in-flight turn (`AdmittedPagedTurn` /
/// `ScheduledTurn`) so later renders cannot evict its prompt metadata while
/// the turn is still queued, prefilling, preempted, or decoding, and so turn
/// completion binds back to this exact turn's rendered spelling.
#[derive(Debug)]
pub struct PendingPromptPin {
    history: Arc<Mutex<TurnTokenHistory>>,
    key: PendingKey,
}

impl Drop for PendingPromptPin {
    fn drop(&mut self) {
        let mut guard = self.history.lock().unwrap_or_else(|e| e.into_inner());
        guard.unpin_active(self.key);
    }
}

/// Pin disposition passed to [`Qwen3Tokenizer::record_turn_token_history_with_pin`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum TurnHistoryPin<'a> {
    /// Admitted turn holding its exact active prompt pin.
    Pinned(&'a PendingPromptPin),
    /// Admitted turn whose active pin was refused (e.g. `MAX_ACTIVE_PINNED_BYTES`
    /// cap) or unavailable (raw token-ID admission): skip Jinja recording rather
    /// than borrowing another active peer's prompt or guessing spelling.
    Refused,
    /// Synchronous runner inside a [`PendingPinScope`] (such as `WholeTurn`
    /// runners called from `chat_turn_core`) or a standalone caller outside
    /// turn admission.
    Ambient,
}

impl<'a> TurnHistoryPin<'a> {
    pub(crate) fn from_option(pin: Option<&'a PendingPromptPin>) -> Self {
        match pin {
            Some(p) => Self::Pinned(p),
            None => Self::Refused,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScopePinState {
    Pinned { history_ptr: usize, key: PendingKey },
    Refused { history_ptr: usize },
}

thread_local! {
    static ACTIVE_PIN_SCOPE: std::cell::Cell<Option<ScopePinState>> =
        const { std::cell::Cell::new(None) };
}

/// Thread-local RAII scope propagating an admitted turn's exact pin disposition
/// into synchronous `WholeTurn` runners called from `chat_turn_core`.
pub(crate) struct PendingPinScope {
    prev: Option<ScopePinState>,
}

impl PendingPinScope {
    pub(crate) fn enter(tokenizer: &Qwen3Tokenizer, pin: Option<&PendingPromptPin>) -> Self {
        let history_ptr = Arc::as_ptr(&tokenizer.turn_history) as usize;
        let next = Some(match pin {
            Some(p) => ScopePinState::Pinned {
                history_ptr,
                key: p.key,
            },
            None => ScopePinState::Refused { history_ptr },
        });
        let prev = ACTIVE_PIN_SCOPE.with(|cell| cell.replace(next));
        Self { prev }
    }
}

impl Drop for PendingPinScope {
    fn drop(&mut self) {
        ACTIVE_PIN_SCOPE.with(|cell| cell.set(self.prev));
    }
}

/// Rendered prompt stashed during a session Jinja render until the turn finishes.
#[derive(Debug)]
struct PendingRenderedPrompt {
    prompt_hash: u64,
    cache_salt: u64,
    text_hash: u64,
    text: String,
    prompt_ids_len: usize,
    offsets: Vec<(u32, u32)>,
    clean_split: Vec<bool>,
    /// Byte index of the first recorded generated token when this prompt itself
    /// spliced an earlier turn (`None` for a cold Turn 1 prompt, in which case
    /// `first_gen_byte` becomes `text.len()` on completion).
    first_gen_byte: Option<usize>,
    approx_bytes: usize,
    access_seq: u64,
}

impl PendingRenderedPrompt {
    fn key(&self) -> PendingKey {
        (
            self.prompt_hash,
            self.cache_salt,
            self.prompt_ids_len,
            self.text_hash,
        )
    }
}

/// Completed Jinja turn stored for subsequent turn splicing.
#[derive(Debug)]
struct JinjaTurnEntry {
    cache_salt: u64,
    /// Hash of the first [`HEADER_HASH_BYTES`] bytes of `full_text` when
    /// `first_gen_byte >= HEADER_HASH_BYTES`; `None` for tiny prompts so
    /// partial-prefix matches before byte 64 are never missed.
    header_hash: Option<u64>,
    full_text: String,
    first_gen_byte: usize,
    tokens: Vec<u32>,
    offsets: Vec<(u32, u32)>,
    clean_split: Vec<bool>,
    approx_bytes: usize,
    access_seq: u64,
}

/// Completed Inkling2 turn stored for subsequent assistant-block matching.
#[derive(Debug)]
struct Inkling2TurnEntry {
    cache_salt: u64,
    tokens: Vec<u32>,
    approx_bytes: usize,
    access_seq: u64,
}

/// Lazily-decoded Jinja token sequence adopted from a persistent SSD anchor.
/// Materialized into a normal [`JinjaTurnEntry`] on first matching
/// `(cache_salt, header_hash)` lookup in [`Qwen3Tokenizer::encode_prompt_with_history`].
#[derive(Clone, Debug)]
struct SeededAdoptedJinjaEntry {
    seed_id: u64,
    cache_salt: u64,
    /// Hash of the first [`HEADER_HASH_BYTES`] bytes of the decoded prefix
    /// (`None` when the decoded prefix is shorter than [`HEADER_HASH_BYTES`]
    /// so short-prompt matches are never missed).
    header_hash: Option<u64>,
    tokens: Arc<[u32]>,
    approx_bytes: usize,
}

/// Result of a successful Jinja splice before stashing into `pending_prompts`.
struct SplicedJinjaPrompt {
    tokens: Vec<u32>,
    offsets_usize: Vec<(usize, usize)>,
    offsets_u32: Vec<(u32, u32)>,
    clean_split: Vec<bool>,
    first_gen_byte: usize,
}

/// Bounded, `cache_salt`-isolated multi-turn token history owned by [`Qwen3Tokenizer`].
#[derive(Debug, Default)]
pub(crate) struct TurnTokenHistory {
    pending_prompts: VecDeque<Arc<PendingRenderedPrompt>>,
    active_prompts: HashMap<PendingKey, ActivePromptSlot>,
    jinja_entries: VecDeque<Arc<JinjaTurnEntry>>,
    seeded_jinja_entries: VecDeque<SeededAdoptedJinjaEntry>,
    inkling2_entries: VecDeque<Arc<Inkling2TurnEntry>>,
    pending_bytes: usize,
    active_bytes: usize,
    history_bytes: usize,
    seeded_jinja_bytes: usize,
    next_seq: u64,
    next_seed_id: u64,
    clear_gen: u64,
    history_gen: u64,
    #[cfg(test)]
    max_history_bytes_override: Option<usize>,
}

impl TurnTokenHistory {
    fn max_history_bytes(&self) -> usize {
        #[cfg(test)]
        if let Some(cap) = self.max_history_bytes_override {
            return cap;
        }
        MAX_HISTORY_BYTES
    }

    fn next_access_seq(&mut self) -> u64 {
        self.next_seq = self.next_seq.wrapping_add(1);
        self.next_seq
    }

    fn next_seed_id(&mut self) -> u64 {
        self.next_seed_id = self.next_seed_id.wrapping_add(1);
        self.next_seed_id
    }

    pub(crate) fn clear(&mut self) {
        self.pending_prompts.clear();
        self.active_prompts.clear();
        self.jinja_entries.clear();
        self.seeded_jinja_entries.clear();
        self.inkling2_entries.clear();
        self.pending_bytes = 0;
        self.active_bytes = 0;
        self.history_bytes = 0;
        self.seeded_jinja_bytes = 0;
        self.clear_gen = self.clear_gen.wrapping_add(1);
        self.history_gen = self.history_gen.wrapping_add(1);
    }

    fn evict_history_to_budget(&mut self, incoming_bytes: usize) {
        let max_history_bytes = self.max_history_bytes();
        while self.history_bytes.saturating_add(incoming_bytes) > max_history_bytes {
            let j_seq = self.jinja_entries.front().map(|e| e.access_seq);
            let i_seq = self.inkling2_entries.front().map(|e| e.access_seq);

            match (j_seq, i_seq) {
                (Some(js), Some(is)) if js <= is => {
                    if let Some(old) = self.jinja_entries.pop_front() {
                        self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
                    }
                }
                (Some(_), Some(_)) | (None, Some(_)) => {
                    if let Some(old) = self.inkling2_entries.pop_front() {
                        self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
                    }
                }
                (Some(_), None) => {
                    if let Some(old) = self.jinja_entries.pop_front() {
                        self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
                    }
                }
                (None, None) => break,
            }
        }
    }

    fn stash_pending(&mut self, mut entry: PendingRenderedPrompt) {
        if entry.approx_bytes > MAX_PENDING_BYTES {
            return;
        }
        let key = entry.key();
        if let Some(pos) = self.pending_prompts.iter().position(|e| e.key() == key)
            && let Some(old) = self.pending_prompts.remove(pos)
        {
            self.pending_bytes = self.pending_bytes.saturating_sub(old.approx_bytes);
        }
        while self.pending_prompts.len() >= MAX_PENDING_PROMPTS
            || self.pending_bytes.saturating_add(entry.approx_bytes) > MAX_PENDING_BYTES
        {
            let Some(old) = self.pending_prompts.pop_front() else {
                break;
            };
            self.pending_bytes = self.pending_bytes.saturating_sub(old.approx_bytes);
        }
        entry.access_seq = self.next_access_seq();
        self.pending_bytes = self.pending_bytes.saturating_add(entry.approx_bytes);
        self.pending_prompts.push_back(Arc::new(entry));
    }

    fn pop_pending(
        &mut self,
        prompt_hash: u64,
        cache_salt: u64,
        prompt_ids_len: usize,
    ) -> Option<Arc<PendingRenderedPrompt>> {
        let pos = self.pending_prompts.iter().rposition(|e| {
            e.prompt_hash == prompt_hash
                && e.cache_salt == cache_salt
                && e.prompt_ids_len == prompt_ids_len
        })?;
        let entry = self.pending_prompts.remove(pos)?;
        self.pending_bytes = self.pending_bytes.saturating_sub(entry.approx_bytes);
        Some(entry)
    }

    fn pin_from_pending(
        &mut self,
        prompt_hash: u64,
        cache_salt: u64,
        prompt_ids_len: usize,
    ) -> Option<PendingKey> {
        // Only consume from this turn's freshly stashed `pending_prompts`
        // (never borrow an active peer's pin on a miss, because a peer in the
        // same salt could hold a different Unicode spelling like NFC vs NFD
        // that normalizes to the same token IDs).
        let entry = self.pop_pending(prompt_hash, cache_salt, prompt_ids_len)?;
        self.pin_direct_arc(entry)
    }

    fn pin_direct(&mut self, entry: PendingRenderedPrompt) -> Option<PendingKey> {
        self.pin_direct_arc(Arc::new(entry))
    }

    fn pin_direct_arc(&mut self, entry: Arc<PendingRenderedPrompt>) -> Option<PendingKey> {
        let key = entry.key();
        if let Some(slot) = self.active_prompts.get_mut(&key) {
            slot.refcount = slot.refcount.saturating_add(1);
            return Some(key);
        }
        if self.active_bytes.saturating_add(entry.approx_bytes) > MAX_ACTIVE_PINNED_BYTES {
            // Drop the refused entry rather than leaving it in `pending_prompts`
            // where an unrelated turn or fallback could misattribute it.
            return None;
        }
        self.active_bytes = self.active_bytes.saturating_add(entry.approx_bytes);
        self.active_prompts
            .insert(key, ActivePromptSlot { refcount: 1, entry });
        Some(key)
    }

    fn unpin_active(&mut self, key: PendingKey) {
        let remove = if let Some(slot) = self.active_prompts.get_mut(&key) {
            slot.refcount = slot.refcount.saturating_sub(1);
            slot.refcount == 0
        } else {
            false
        };
        if remove && let Some(old) = self.active_prompts.remove(&key) {
            self.active_bytes = self.active_bytes.saturating_sub(old.entry.approx_bytes);
        }
    }

    fn get_active_exact(&self, key: PendingKey) -> Option<Arc<PendingRenderedPrompt>> {
        self.active_prompts
            .get(&key)
            .map(|slot| Arc::clone(&slot.entry))
    }

    fn has_active_match(&self, prompt_hash: u64, cache_salt: u64, prompt_ids_len: usize) -> bool {
        self.active_prompts
            .keys()
            .any(|k| k.0 == prompt_hash && k.1 == cache_salt && k.2 == prompt_ids_len)
    }

    fn get_unpinned_pending(
        &self,
        prompt_hash: u64,
        cache_salt: u64,
        prompt_ids_len: usize,
    ) -> Option<Arc<PendingRenderedPrompt>> {
        self.pending_prompts
            .iter()
            .rposition(|e| {
                e.prompt_hash == prompt_hash
                    && e.cache_salt == cache_salt
                    && e.prompt_ids_len == prompt_ids_len
            })
            .map(|pos| Arc::clone(&self.pending_prompts[pos]))
    }

    /// Find the longest completed Jinja entry for `cache_salt` whose recorded
    /// token sequence is a prefix of `tokens`. When `preferred_text` is given
    /// (this turn's raw rendered text), entries whose `full_text` shares a
    /// longer raw byte prefix with `preferred_text` win ties over other
    /// token-equivalent spellings (e.g. NFD vs NFC).
    fn find_longest_jinja_token_prefix(
        &self,
        cache_salt: u64,
        tokens: &[u32],
        preferred_text: Option<&str>,
    ) -> Option<Arc<JinjaTurnEntry>> {
        let mut best: Option<(&Arc<JinjaTurnEntry>, usize, usize)> = None;
        for entry in &self.jinja_entries {
            if entry.cache_salt != cache_salt || entry.tokens.len() > tokens.len() {
                continue;
            }
            if !tokens.starts_with(&entry.tokens) {
                continue;
            }
            let text_lcp = preferred_text.map_or(0, |pref| {
                longest_common_utf8_prefix_bytes(pref, &entry.full_text)
            });
            let tok_len = entry.tokens.len();
            let is_better = match best {
                None => true,
                Some((_, best_tok_len, best_text_lcp)) => {
                    (tok_len, text_lcp) >= (best_tok_len, best_text_lcp)
                }
            };
            if is_better {
                best = Some((entry, tok_len, text_lcp));
            }
        }
        best.map(|(e, _, _)| Arc::clone(e))
    }

    fn insert_jinja(&mut self, mut entry: JinjaTurnEntry) -> Arc<JinjaTurnEntry> {
        if entry.approx_bytes > self.max_history_bytes() {
            return Arc::new(entry);
        }
        if let Some(pos) = self.jinja_entries.iter().position(|e| {
            e.cache_salt == entry.cache_salt
                && e.full_text == entry.full_text
                && e.tokens == entry.tokens
        }) && let Some(old) = self.jinja_entries.remove(pos)
        {
            self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
        }
        while self.jinja_entries.len() >= MAX_JINJA_ENTRIES {
            if let Some(old) = self.jinja_entries.pop_front() {
                self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
            }
        }
        self.evict_history_to_budget(entry.approx_bytes);
        entry.access_seq = self.next_access_seq();
        self.history_bytes = self.history_bytes.saturating_add(entry.approx_bytes);
        let arc = Arc::new(entry);
        self.jinja_entries.push_back(Arc::clone(&arc));
        self.history_gen = self.history_gen.wrapping_add(1);
        arc
    }

    fn insert_inkling2(&mut self, mut entry: Inkling2TurnEntry) {
        if entry.approx_bytes > self.max_history_bytes() {
            return;
        }
        if let Some(pos) = self
            .inkling2_entries
            .iter()
            .position(|e| e.cache_salt == entry.cache_salt && e.tokens == entry.tokens)
            && let Some(old) = self.inkling2_entries.remove(pos)
        {
            self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
        }
        while self.inkling2_entries.len() >= MAX_INKLING2_ENTRIES {
            if let Some(old) = self.inkling2_entries.pop_front() {
                self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
            }
        }
        self.evict_history_to_budget(entry.approx_bytes);
        entry.access_seq = self.next_access_seq();
        self.history_bytes = self.history_bytes.saturating_add(entry.approx_bytes);
        self.inkling2_entries.push_back(Arc::new(entry));
        self.history_gen = self.history_gen.wrapping_add(1);
    }

    fn insert_seeded_jinja(&mut self, mut entry: SeededAdoptedJinjaEntry) {
        if entry.approx_bytes > MAX_SEEDED_JINJA_BYTES {
            return;
        }
        if let Some(pos) = self
            .seeded_jinja_entries
            .iter()
            .position(|e| e.cache_salt == entry.cache_salt && e.tokens == entry.tokens)
            && let Some(old) = self.seeded_jinja_entries.remove(pos)
        {
            self.seeded_jinja_bytes = self.seeded_jinja_bytes.saturating_sub(old.approx_bytes);
        }
        while self.seeded_jinja_entries.len() >= MAX_SEEDED_JINJA_ENTRIES
            || self.seeded_jinja_bytes.saturating_add(entry.approx_bytes) > MAX_SEEDED_JINJA_BYTES
        {
            let Some(old) = self.seeded_jinja_entries.pop_front() else {
                break;
            };
            self.seeded_jinja_bytes = self.seeded_jinja_bytes.saturating_sub(old.approx_bytes);
        }
        entry.seed_id = self.next_seed_id();
        self.seeded_jinja_bytes = self.seeded_jinja_bytes.saturating_add(entry.approx_bytes);
        self.seeded_jinja_entries.push_back(entry);
        self.history_gen = self.history_gen.wrapping_add(1);
    }

    /// Non-destructively snapshot all lazy seeded Jinja entries matching
    /// `(cache_salt, query_header)` (in oldest-to-newest order), leaving
    /// `seeded_jinja_entries` intact until a winning match is selected.
    fn matching_seeded_jinja(
        &self,
        cache_salt: u64,
        query_header: Option<u64>,
    ) -> (u64, Vec<SeededAdoptedJinjaEntry>) {
        if self.seeded_jinja_entries.is_empty() {
            return (self.clear_gen, Vec::new());
        }
        let mut matched = Vec::new();
        for entry in &self.seeded_jinja_entries {
            let header_matches = match (entry.header_hash, query_header) {
                (Some(eh), Some(qh)) => eh == qh,
                _ => true,
            };
            if entry.cache_salt == cache_salt && header_matches {
                matched.push(entry.clone());
            }
        }
        (self.clear_gen, matched)
    }

    fn remove_seeded_jinja_by_id(&mut self, seed_id: u64) {
        if let Some(pos) = self
            .seeded_jinja_entries
            .iter()
            .position(|e| e.seed_id == seed_id)
            && let Some(old) = self.seeded_jinja_entries.remove(pos)
        {
            self.seeded_jinja_bytes = self.seeded_jinja_bytes.saturating_sub(old.approx_bytes);
        }
    }

    /// Find the Jinja entry for `cache_salt` maximizing `lcp_bytes > entry.first_gen_byte`.
    /// Ties prefer the more recently used entry (later index in `jinja_entries`).
    fn find_best_jinja_candidate(
        &mut self,
        cache_salt: u64,
        full_text: &str,
    ) -> Option<(Arc<JinjaTurnEntry>, usize)> {
        let query_header = (full_text.len() >= HEADER_HASH_BYTES)
            .then(|| hash_bytes(&full_text.as_bytes()[..HEADER_HASH_BYTES]));

        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.jinja_entries.iter().enumerate() {
            if entry.cache_salt != cache_salt || full_text.len() <= entry.first_gen_byte {
                continue;
            }
            if let Some(entry_header) = entry.header_hash
                && let Some(qh) = query_header
                && qh != entry_header
            {
                continue;
            }
            let lcp = longest_common_utf8_prefix_bytes(full_text, &entry.full_text);
            if lcp <= entry.first_gen_byte {
                continue;
            }
            if best.is_none_or(|(_, best_lcp)| lcp >= best_lcp) {
                best = Some((idx, lcp));
            }
        }

        let (best_idx, best_lcp) = best?;
        let entry = self.jinja_entries.remove(best_idx)?;
        let mut refreshed = entry;
        if let Some(inner) = Arc::get_mut(&mut refreshed) {
            inner.access_seq = self.next_access_seq();
        }
        self.jinja_entries.push_back(Arc::clone(&refreshed));
        Some((refreshed, best_lcp))
    }

    /// Snapshot all Inkling2 entries matching `cache_salt` whose tokens strictly
    /// extend `emitted_prefix`.
    fn matching_inkling2_candidates(
        &self,
        cache_salt: u64,
        emitted_prefix: &[u32],
    ) -> Vec<Arc<Inkling2TurnEntry>> {
        let mut matches = Vec::new();
        for entry in &self.inkling2_entries {
            if entry.cache_salt == cache_salt
                && entry.tokens.len() > emitted_prefix.len()
                && entry.tokens.starts_with(emitted_prefix)
            {
                matches.push(Arc::clone(entry));
            }
        }
        matches
    }

    /// Touch a winning Inkling2 entry (by Arc pointer identity) to MRU.
    fn touch_inkling2_entry(&mut self, winner: &Arc<Inkling2TurnEntry>) {
        if let Some(pos) = self
            .inkling2_entries
            .iter()
            .position(|e| Arc::ptr_eq(e, winner))
            && let Some(mut entry) = self.inkling2_entries.remove(pos)
        {
            if let Some(inner) = Arc::get_mut(&mut entry) {
                inner.access_seq = self.next_access_seq();
            }
            self.inkling2_entries.push_back(entry);
        }
    }
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(out)
}

pub(crate) fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update((tokens.len() as u64).to_le_bytes());
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding bytes and on little-endian targets its
        // in-memory representation is identical to `t.to_le_bytes()`.
        // `tokens.as_ptr()` is always non-null and valid for
        // `size_of_val(tokens)` initialized bytes (including empty slices).
        let bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr().cast::<u8>(), std::mem::size_of_val(tokens))
        };
        hasher.update(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &t in tokens {
            hasher.update(t.to_le_bytes());
        }
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(out)
}

#[derive(Clone, Copy)]
struct StashedPromptHash {
    history_ptr: usize,
    tokens_ptr: usize,
    tokens_len: usize,
    cache_salt: u64,
    first_token: u32,
    mid_token: u32,
    last_token: u32,
    prompt_hash: u64,
}

thread_local! {
    /// Single-slot cache of the SHA-256 prompt hash computed while stashing
    /// `pending_prompts` inside `encode_prompt_with_history`, immediately
    /// consumed via `.take()` on the same thread by `pin_pending_prompt` or
    /// `register_and_pin_continuation_prompt` so long prompts are not hashed
    /// twice.
    static LAST_STASHED_PROMPT_HASH: std::cell::Cell<Option<StashedPromptHash>> =
        const { std::cell::Cell::new(None) };
}

fn starts_with_combining_or_zwj(s: &str) -> bool {
    s.chars().next().is_some_and(|ch| {
        ch == '\u{200D}'
            || unicode_normalization::char::is_combining_mark(ch)
            || unicode_normalization::char::canonical_combining_class(ch) != 0
    })
}

/// Extract sorted, non-overlapping pre-normalization added-token spans
/// (`added_token.normalized == false`) from `canonical_added`.
///
/// In `tokenizers` (`AddedVocabulary::extract_and_normalize`), ONLY added
/// tokens with `normalized == false` split the input *before* the normalizer
/// runs. Normalized added tokens (`normalized == true`) are extracted *after*
/// normalization and therefore do NOT isolate normalization segments.
fn pre_normalization_added_spans(
    canonical_added: &[(usize, usize, u32)],
    is_pre_norm_added: impl Fn(u32) -> bool,
) -> Vec<(usize, usize)> {
    canonical_added
        .iter()
        .filter(|&&(_, _, id)| is_pre_norm_added(id))
        .map(|&(s, e, _)| (s, e))
        .collect()
}

/// Find the enclosing pre-normalization segment `[seg_start, seg_end]` around
/// `split_byte` in `full_text` given sorted, non-overlapping `pre_norm_added`
/// spans (`O(log N)` binary search).
///
/// Returns `None` when `split_byte` falls strictly inside a pre-normalization
/// added token (`s < split_byte < e`).
fn enclosing_non_added_segment(
    pre_norm_added: &[(usize, usize)],
    text_len: usize,
    split_byte: usize,
) -> Option<(usize, usize)> {
    let idx = pre_norm_added.partition_point(|&(_, e)| e <= split_byte);
    let seg_start = idx.checked_sub(1).map_or(0, |i| pre_norm_added[i].1);
    let seg_end = if let Some(&(s, _)) = pre_norm_added.get(idx) {
        if s < split_byte {
            return None;
        }
        s
    } else {
        text_len
    };
    Some((seg_start, seg_end))
}

/// Returns `true` if `tokenizer`'s configured normalizer does not commute with
/// splitting `segment` at `split_rel` — i.e.
/// `norm(segment[..split_rel]) ++ norm(segment[split_rel..]) != norm(segment)`.
///
/// This checks the exact pre-normalization segment with zero synthetic
/// sentinels and no fixed context window, catching cross-seam NFC/NFKC
/// compositions (including Hangul Jamo `U+1100 + U+1161 -> U+AC00`), `Strip`
/// dropping interior whitespace on standalone suffix encoding, `Prepend`
/// injecting a mid-segment prefix, and arbitrary `Replace`/regex rewrites
/// across the seam.
fn normalizer_splits_segment(tokenizer: &Tokenizer, segment: &str, split_rel: usize) -> bool {
    if split_rel == 0 || split_rel >= segment.len() || !segment.is_char_boundary(split_rel) {
        return false;
    }
    let Some(normalizer) = tokenizer.get_normalizer() else {
        return false;
    };
    let mut ns_left = NormalizedString::from(&segment[..split_rel]);
    let mut ns_right = NormalizedString::from(&segment[split_rel..]);
    let mut ns_both = NormalizedString::from(segment);
    if normalizer.normalize(&mut ns_left).is_err()
        || normalizer.normalize(&mut ns_right).is_err()
        || normalizer.normalize(&mut ns_both).is_err()
    {
        return true;
    }
    let l = ns_left.get();
    let r = ns_right.get();
    let b = ns_both.get();
    !(b.len() == l.len() + r.len() && b.starts_with(l) && b.ends_with(r))
}

/// Returns `true` if joining `gen_text` onto `pending.text` at `join_byte`
/// alters how `tokenizer`'s normalizer normalizes the prompt prefix
/// (`full_text[seg_start..join_byte]`).
///
/// Catches right-`Strip` stripping a trailing newline at the end of Turn 1's
/// generation prompt (`assistant\n` -> `assistant`) that survives cold encoding
/// once followed by generated text (`assistant\nab`), as well as cross-join NFC
/// composition or `Replace` rewrites, while allowing `Prepend("▁")` and
/// `Replace(" ", "▁")` cleanly.
fn normalizer_alters_prefix_join(
    tokenizer: &Arc<Tokenizer>,
    full_text: &str,
    join_byte: usize,
) -> bool {
    if join_byte == 0 || join_byte >= full_text.len() || !full_text.is_char_boundary(join_byte) {
        return false;
    }
    let Some(normalizer) = tokenizer.get_normalizer() else {
        return false;
    };
    let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    let canonical_added = extract_canonical_added_tokens(tokenizer, full_text);
    let pre_norm_added = pre_normalization_added_spans(&canonical_added, |id| {
        added.get(&id).is_some_and(|tok| !tok.normalized)
    });
    let Some((seg_start, seg_end)) =
        enclosing_non_added_segment(&pre_norm_added, full_text.len(), join_byte)
    else {
        return true;
    };
    if join_byte == seg_start || join_byte == seg_end {
        return false;
    }
    let segment = &full_text[seg_start..seg_end];
    let join_rel = join_byte - seg_start;
    let mut ns_left = NormalizedString::from(&segment[..join_rel]);
    let mut ns_both = NormalizedString::from(segment);
    if normalizer.normalize(&mut ns_left).is_err() || normalizer.normalize(&mut ns_both).is_err() {
        return true;
    }
    let left_range = ns_both.convert_offsets(tokenizers::tokenizer::normalizer::Range::Original(
        0..join_rel,
    ));
    let right_range = ns_both.convert_offsets(tokenizers::tokenizer::normalizer::Range::Original(
        join_rel..segment.len(),
    ));
    if ns_left.is_empty() {
        left_range.is_some_and(|lr| lr.end > 0) || right_range.is_some_and(|rr| rr.start > 0)
    } else {
        let Some(lr) = left_range else {
            return true;
        };
        if ns_both.get().get(..lr.end) != Some(ns_left.get()) {
            return true;
        }
        right_range.is_some_and(|rr| rr.start < lr.end)
    }
}

/// Convert `Encoding::get_offsets()` into `u32` pairs and clean-split flags.
///
/// Marks a token `clean_split = false` whenever its span is empty/synthetic
/// `(0, 0)`, inverted, out of bounds, non-monotonic, not on UTF-8 char
/// boundaries, or overlapped by the immediately following token (e.g. a
/// multi-byte UTF-8 character split across constituent byte-level tokens).
fn offsets_and_clean_split_from_encode(
    text: &str,
    offsets: &[(usize, usize)],
    base_byte: usize,
) -> Option<(Vec<(u32, u32)>, Vec<bool>)> {
    let max_byte = base_byte.checked_add(text.len())?;
    if max_byte > u32::MAX as usize {
        return None;
    }
    let mut out_offsets = Vec::with_capacity(offsets.len());
    let mut clean = vec![false; offsets.len()];
    let mut max_end = 0usize;

    for (i, &(start, end)) in offsets.iter().enumerate() {
        let stored = if start == 0 && end == 0 {
            (0u32, 0u32)
        } else if start <= end && end <= text.len() {
            ((base_byte + start) as u32, (base_byte + end) as u32)
        } else {
            let clamped = (base_byte + max_end.min(text.len())) as u32;
            (clamped, clamped)
        };
        out_offsets.push(stored);

        if start >= end || end > text.len() || end < max_end {
            continue;
        }
        max_end = end;
        if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
            continue;
        }
        let next_overlaps = offsets
            .get(i + 1)
            .is_some_and(|&(ns, ne)| (ns == 0 && ne == 0) || ns < end);
        if !next_overlaps {
            clean[i] = true;
        }
    }
    Some((out_offsets, clean))
}

/// Decode `generated_body` with `skip_special_tokens = false` while tracking
/// exact UTF-8 byte spans (shifted by `base_byte`) and clean-split markers.
///
/// Multi-byte UTF-8 characters split across 2–4 byte-fallback tokens receive
/// their completed character span on all constituent tokens while marking
/// **only** the completing token as `clean_split = true`. Returns `None` if
/// decoding fails, offsets overflow `u32`, or incremental `DecodeStream` output
/// diverges from batch `tokenizer.decode(generated_body, false)`.
fn decode_generated_with_offsets(
    tokenizer: &Tokenizer,
    base_byte: usize,
    generated_body: &[u32],
) -> Option<(String, Vec<(u32, u32)>, Vec<bool>)> {
    if generated_body.is_empty() {
        return None;
    }
    let full_decoded = tokenizer.decode(generated_body, false).ok()?;
    if full_decoded.is_empty() {
        return None;
    }
    let final_end = base_byte.checked_add(full_decoded.len())?;
    if final_end > u32::MAX as usize {
        return None;
    }

    let mut ds = tokenizer.decode_stream(false);
    let mut accumulated = String::with_capacity(full_decoded.len());
    let mut offsets = Vec::with_capacity(generated_body.len());
    let mut clean = Vec::with_capacity(generated_body.len());
    let mut pending_start: Option<usize> = None;

    for (idx, &tid) in generated_body.iter().enumerate() {
        match ds.step(tid) {
            Ok(Some(piece)) => {
                let start_byte = base_byte + accumulated.len();
                accumulated.push_str(&piece);
                let end_byte = base_byte + accumulated.len();
                if end_byte > final_end {
                    return None;
                }
                let span = (start_byte as u32, end_byte as u32);
                if let Some(ps) = pending_start.take() {
                    for slot in &mut offsets[ps..idx] {
                        *slot = span;
                    }
                }
                offsets.push(span);
                clean.push(!piece.is_empty() && !piece.ends_with('\u{FFFD}'));
            }
            Ok(None) => {
                let cur = (base_byte + accumulated.len()) as u32;
                offsets.push((cur, cur));
                clean.push(false);
                if pending_start.is_none() {
                    pending_start = Some(idx);
                }
            }
            Err(_) => {
                let prefix_decoded = tokenizer.decode(&generated_body[..=idx], false).ok()?;
                if !prefix_decoded.starts_with(&accumulated) {
                    return None;
                }
                if prefix_decoded.ends_with('\u{FFFD}') {
                    let cur = (base_byte + accumulated.len()) as u32;
                    offsets.push((cur, cur));
                    clean.push(false);
                    if pending_start.is_none() {
                        pending_start = Some(idx);
                    }
                    // Cannot reliably preserve buffered incomplete bytes across a fresh stream;
                    // continue only if the remaining tokens are empty.
                    if idx + 1 < generated_body.len() {
                        return None;
                    }
                } else {
                    let piece = &prefix_decoded[accumulated.len()..];
                    if piece.is_empty() {
                        let cur = (base_byte + accumulated.len()) as u32;
                        offsets.push((cur, cur));
                        clean.push(false);
                        if pending_start.is_none() {
                            pending_start = Some(idx);
                        }
                    } else {
                        let start_byte = base_byte + accumulated.len();
                        accumulated.push_str(piece);
                        let end_byte = base_byte + accumulated.len();
                        if end_byte > final_end {
                            return None;
                        }
                        let span = (start_byte as u32, end_byte as u32);
                        if let Some(ps) = pending_start.take() {
                            for slot in &mut offsets[ps..idx] {
                                *slot = span;
                            }
                        }
                        offsets.push(span);
                        clean.push(true);
                    }
                    ds = tokenizer.decode_stream(false);
                    let _ = ds.step(tid);
                }
            }
        }
    }

    if accumulated != full_decoded {
        let tail = full_decoded.strip_prefix(&accumulated)?;
        let ps = pending_start?;
        let tail_start = base_byte + accumulated.len();
        accumulated.push_str(tail);
        let tail_end = base_byte + accumulated.len();
        let span = (tail_start as u32, tail_end as u32);
        for slot in &mut offsets[ps..] {
            *slot = span;
        }
        // Leave `clean[ps..]` false because the tail was still buffered in `DecodeStream`.
    }

    debug_assert_eq!(accumulated, full_decoded);
    debug_assert_eq!(offsets.len(), generated_body.len());
    debug_assert_eq!(clean.len(), generated_body.len());
    Some((accumulated, offsets, clean))
}

fn find_largest_clean_split(
    entry: &JinjaTurnEntry,
    max_k: usize,
    max_byte: usize,
) -> Option<usize> {
    let upper = max_k.min(entry.tokens.len());
    for k in (1..=upper).rev() {
        let end_byte = entry.offsets[k - 1].1 as usize;
        if end_byte <= entry.first_gen_byte {
            break;
        }
        if entry.clean_split[k - 1] && end_byte <= max_byte {
            return Some(k);
        }
    }
    None
}

fn find_preceding_added_clean_split(
    entry: &JinjaTurnEntry,
    before_k: usize,
    is_added: impl Fn(u32) -> bool,
) -> Option<usize> {
    for k in (1..before_k).rev() {
        let end_byte = entry.offsets[k - 1].1 as usize;
        if end_byte <= entry.first_gen_byte {
            break;
        }
        if entry.clean_split[k - 1] && is_added(entry.tokens[k - 1]) {
            return Some(k);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn has_spurious_metaspace_leading_space(
    tokenizer: &Arc<Tokenizer>,
    is_added: impl Fn(u32) -> bool,
    full_text: &str,
    entry: &JinjaTurnEntry,
    k: usize,
    split_byte: usize,
    suffix_text: &str,
    suffix_ids: &[u32],
    suffix_offsets: &[(usize, usize)],
) -> bool {
    let Some(&first_id) = suffix_ids.first() else {
        return false;
    };
    if suffix_text.starts_with(' ') || suffix_text.starts_with('\u{2581}') || is_added(first_id) {
        return false;
    }
    let dec_starts_space = tokenizer
        .decode(&[first_id], false)
        .is_ok_and(|s| s.starts_with(' '));
    let tok_starts_metaspace = tokenizer
        .id_to_token(first_id)
        .is_some_and(|t| t.starts_with('\u{2581}'));
    if !dec_starts_space && !tok_starts_metaspace {
        return false;
    }

    // `first_id` carries a prepended space (`▁` or `' '`) that `suffix_text` does
    // not start with. Accept it ONLY if the immediately preceding token is an
    // added token AND encoding `[prev_token][suffix_head]` in context produces the
    // exact same `[prev_id, first_id]` transition (e.g. `Metaspace(Always)` after
    // an added token).
    let prev_id = entry.tokens[k - 1];
    let prev_start = entry.offsets[k - 1].0 as usize;
    if !is_added(prev_id) || prev_start >= split_byte || !full_text.is_char_boundary(prev_start) {
        return true;
    }
    let first_tok_len = suffix_offsets.first().map_or(16, |&(_, e)| e).max(16);
    let mut probe_end = split_byte
        .saturating_add(first_tok_len)
        .min(full_text.len());
    while probe_end < full_text.len() && !full_text.is_char_boundary(probe_end) {
        probe_end += 1;
    }
    match Qwen3Tokenizer::encode_internal(tokenizer, &full_text[prev_start..probe_end], Some(false))
    {
        Ok(probe) => {
            let probe_ids = probe.get_ids();
            !(probe_ids.len() >= 2 && probe_ids[0] == prev_id && probe_ids[1] == first_id)
        }
        Err(_) => true,
    }
}

/// Extract every canonical added/special token `(orig_start, orig_end, id)`
/// that HF `Tokenizer::encode_internal(..., Some(false))` would match in `text`
/// (honoring `single_word`, `lstrip`, `rstrip`, `normalized`, and
/// `encode_special_tokens` without running BPE).
fn extract_canonical_added_tokens(
    tokenizer: &Arc<Tokenizer>,
    text: &str,
) -> Vec<(usize, usize, u32)> {
    let pre = tokenizer
        .get_added_vocabulary()
        .extract_and_normalize(tokenizer.get_normalizer(), text);
    pre.get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .filter_map(|(_, (s, e), tokens)| {
            let toks = tokens.as_ref()?;
            (toks.len() == 1).then(|| (s, e, toks[0].id))
        })
        .collect()
}

/// Compare the canonical added tokens overlapping `0..split_byte` against the
/// added tokens actually present in `entry.tokens[..k]`.
///
/// Returns `Some(mismatch_byte)` at the earliest byte where:
/// - a canonical added token straddles `split_byte` (`s < split_byte < e`),
/// - a canonical added token in `0..split_byte` is missing from `entry.tokens[..k]`
///   (e.g. a prior turn emitted ordinary tokens spelling `<|im_end|>` or `</think>`),
/// - or `entry.tokens[..k]` carries an added token whose `(start, end, id)` does
///   not match the canonical added token list.
fn first_prefix_added_mismatch(
    canonical_added: &[(usize, usize, u32)],
    entry: &JinjaTurnEntry,
    k: usize,
    split_byte: usize,
    is_added: impl Fn(u32) -> bool,
) -> Option<usize> {
    let mut earliest_mismatch: Option<usize> = None;
    let mut record = |byte: usize| {
        earliest_mismatch = Some(earliest_mismatch.map_or(byte, |cur| cur.min(byte)));
    };

    let mut canonical_prefix = canonical_added
        .iter()
        .copied()
        .take_while(|&(s, _, _)| s < split_byte);
    let mut canonical_complete: Vec<(usize, usize, u32)> = Vec::new();
    for (s, e, id) in &mut canonical_prefix {
        if e > split_byte {
            record(s);
        } else {
            canonical_complete.push((s, e, id));
        }
    }

    let mut canon_iter = canonical_complete.into_iter();
    let mut entry_iter = (0..k).filter_map(|i| {
        let id = entry.tokens[i];
        is_added(id).then(|| (entry.offsets[i].0 as usize, entry.offsets[i].1 as usize, id))
    });

    loop {
        match (canon_iter.next(), entry_iter.next()) {
            (None, None) => break,
            (Some(c), Some(e)) => {
                if c != e {
                    record(c.0.min(e.0));
                    break;
                }
            }
            (Some(c), None) => {
                record(c.0);
                break;
            }
            (None, Some(e)) => {
                record(e.0);
                break;
            }
        }
    }

    earliest_mismatch
}

/// Verify that the added tokens matched inside `suffix_enc` (shifted by
/// `split_byte`) exactly match the canonical added tokens for `full_text` with
/// `start >= split_byte` (catching e.g. `single_word` or `lstrip` boundary
/// artifacts introduced by encoding `full_text[split_byte..]` standalone).
fn suffix_added_tokens_match(
    canonical_added: &[(usize, usize, u32)],
    split_byte: usize,
    suffix_ids: &[u32],
    suffix_offsets: &[(usize, usize)],
    is_added: impl Fn(u32) -> bool,
) -> bool {
    let canon_suffix = canonical_added
        .iter()
        .copied()
        .skip_while(|&(s, _, _)| s < split_byte);
    let actual_suffix = suffix_ids
        .iter()
        .zip(suffix_offsets.iter())
        .filter_map(|(&id, &(s, e))| is_added(id).then_some((split_byte + s, split_byte + e, id)));
    canon_suffix.eq(actual_suffix)
}

fn try_splice_jinja_entry(
    tokenizer: &Arc<Tokenizer>,
    full_text: &str,
    entry: &JinjaTurnEntry,
    lcp_bytes: usize,
) -> Result<Option<SplicedJinjaPrompt>> {
    // Fail open when tokenizer truncation or padding is configured so warm
    // replay can never bypass the tokenizer's configured length constraints.
    if tokenizer.get_truncation().is_some() || tokenizer.get_padding().is_some() {
        return Ok(None);
    }
    let Some(mut k) = find_largest_clean_split(entry, entry.tokens.len(), lcp_bytes) else {
        return Ok(None);
    };
    let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    let canonical_added = extract_canonical_added_tokens(tokenizer, full_text);
    let pre_norm_added = pre_normalization_added_spans(&canonical_added, |id| {
        added.get(&id).is_some_and(|tok| !tok.normalized)
    });

    for _ in 0..MAX_SEAM_RETRIES {
        let mut split_byte = entry.offsets[k - 1].1 as usize;
        if split_byte <= entry.first_gen_byte
            || split_byte > full_text.len()
            || !full_text.is_char_boundary(split_byte)
        {
            return Ok(None);
        }

        // Guard 1: never split immediately before a combining mark / ZWJ or
        // inside a pre-normalization segment where the tokenizer's normalizer
        // does not commute with splitting (e.g. NFC Hangul Jamo U+1100+U+1161
        // -> U+AC00, `Strip` dropping interior whitespace, `Prepend` injecting
        // a mid-segment prefix, or cross-seam `Replace`). Pre-normalization
        // added-token boundaries (`normalized == false`, e.g. `<|im_end|>`)
        // are already split points in cold `AddedVocabulary::extract_and_normalize`,
        // so they pass in O(log N); normalized added tokens (`normalized == true`)
        // remain inside their enclosing normalization segment.
        if split_byte < full_text.len() {
            let mut norm_backoffs = 0usize;
            loop {
                if starts_with_combining_or_zwj(&full_text[split_byte..]) {
                    let Some(prev_k) = find_largest_clean_split(entry, k - 1, split_byte - 1)
                    else {
                        return Ok(None);
                    };
                    k = prev_k;
                    split_byte = entry.offsets[k - 1].1 as usize;
                    if split_byte <= entry.first_gen_byte || !full_text.is_char_boundary(split_byte)
                    {
                        return Ok(None);
                    }
                    continue;
                }
                if let Some((seg_start, seg_end)) =
                    enclosing_non_added_segment(&pre_norm_added, full_text.len(), split_byte)
                    && split_byte > seg_start
                    && split_byte < seg_end
                    && normalizer_splits_segment(
                        tokenizer,
                        &full_text[seg_start..seg_end],
                        split_byte - seg_start,
                    )
                {
                    // Try up to 4 local token backoffs for local rewrites
                    // (Hangul Jamo, interior space under Strip, local Replace).
                    // If still failing (e.g. global Prepend inside a long
                    // segment), jump straight to the preceding added boundary
                    // `seg_start` in O(1) to avoid quadratic scanning.
                    let cap_byte = if norm_backoffs < 4 {
                        norm_backoffs += 1;
                        split_byte - 1
                    } else if seg_start > entry.first_gen_byte {
                        norm_backoffs = 0;
                        seg_start
                    } else {
                        return Ok(None);
                    };
                    let Some(prev_k) = find_largest_clean_split(entry, k - 1, cap_byte) else {
                        return Ok(None);
                    };
                    k = prev_k;
                    split_byte = entry.offsets[k - 1].1 as usize;
                    if split_byte <= entry.first_gen_byte || !full_text.is_char_boundary(split_byte)
                    {
                        return Ok(None);
                    }
                    continue;
                }
                break;
            }
        }

        // Guard 2: verify every canonical added/control token in `0..split_byte`
        // (and across `split_byte`) appears in `entry.tokens[..k]` with the exact
        // same ID and byte span, preventing ordinary tokens from ever replacing a
        // template delimiter like `<|im_end|>` or `</think>`.
        if let Some(mismatch_byte) =
            first_prefix_added_mismatch(&canonical_added, entry, k, split_byte, |id| {
                added.contains_key(&id)
            })
        {
            let cap_byte = if mismatch_byte < split_byte {
                mismatch_byte
            } else {
                split_byte.saturating_sub(1)
            };
            let Some(prev_k) = find_largest_clean_split(entry, k - 1, cap_byte) else {
                return Ok(None);
            };
            k = prev_k;
            continue;
        }

        // Exact full-text match (after Guard 2 proved full added-token parity).
        if split_byte == full_text.len() {
            let tokens = entry.tokens[..k].to_vec();
            let offsets_u32 = entry.offsets[..k].to_vec();
            let offsets_usize = offsets_u32
                .iter()
                .map(|&(s, e)| (s as usize, e as usize))
                .collect();
            let clean_split = entry.clean_split[..k].to_vec();
            return Ok(Some(SplicedJinjaPrompt {
                tokens,
                offsets_usize,
                offsets_u32,
                clean_split,
                first_gen_byte: entry.first_gen_byte,
            }));
        }

        // Guard 2b + Guard 3: encode suffix once, verify suffix added-token parity
        // against `full_text`, and reject spurious Metaspace/SentencePiece leading
        // spaces when `suffix_text` does not start with a space.
        let suffix_text = &full_text[split_byte..];
        let suffix_enc = Qwen3Tokenizer::encode_internal(tokenizer, suffix_text, Some(false))?;
        let suffix_ids = suffix_enc.get_ids();
        let suffix_offsets = suffix_enc.get_offsets();
        if !suffix_added_tokens_match(
            &canonical_added,
            split_byte,
            suffix_ids,
            suffix_offsets,
            |id| added.contains_key(&id),
        ) {
            let Some(prev_k) = find_largest_clean_split(entry, k - 1, split_byte.saturating_sub(1))
            else {
                return Ok(None);
            };
            k = prev_k;
            continue;
        }
        if has_spurious_metaspace_leading_space(
            tokenizer,
            |id| added.contains_key(&id),
            full_text,
            entry,
            k,
            split_byte,
            suffix_text,
            suffix_ids,
            suffix_offsets,
        ) {
            let Some(prev_k) =
                find_preceding_added_clean_split(entry, k, |id| added.contains_key(&id))
            else {
                return Ok(None);
            };
            k = prev_k;
            continue;
        }

        // Assemble spliced tokens, usize offsets (for breakpoint mapping), and
        // u32 offsets + clean_split (for pending prompt chaining).
        let mut tokens = Vec::with_capacity(k + suffix_ids.len());
        tokens.extend_from_slice(&entry.tokens[..k]);
        tokens.extend_from_slice(suffix_ids);

        let mut offsets_usize = Vec::with_capacity(tokens.len());
        offsets_usize.extend(
            entry.offsets[..k]
                .iter()
                .map(|&(s, e)| (s as usize, e as usize)),
        );
        offsets_usize.extend(suffix_offsets.iter().map(|&(s, e)| {
            if s == 0 && e == 0 {
                (0, 0)
            } else {
                (split_byte + s, split_byte + e)
            }
        }));

        let (offsets_u32, clean_split) = if let Some((suffix_u32, suffix_clean)) =
            offsets_and_clean_split_from_encode(suffix_text, suffix_offsets, split_byte)
        {
            let mut u32_all = Vec::with_capacity(tokens.len());
            u32_all.extend_from_slice(&entry.offsets[..k]);
            u32_all.extend_from_slice(&suffix_u32);

            let mut clean_all = Vec::with_capacity(tokens.len());
            clean_all.extend_from_slice(&entry.clean_split[..k]);
            clean_all.extend_from_slice(&suffix_clean);
            (u32_all, clean_all)
        } else {
            (Vec::new(), Vec::new())
        };

        return Ok(Some(SplicedJinjaPrompt {
            tokens,
            offsets_usize,
            offsets_u32,
            clean_split,
            first_gen_byte: entry.first_gen_byte,
        }));
    }

    Ok(None)
}

/// Walk `cand` (a non-special token slice from a recorded Inkling2 turn) with
/// `DecodeStream(false)` to find the longest clean UTF-8 prefix matching
/// `payload`.
///
/// Returns `(clean_splits, matched_offsets)` where `clean_splits` lists
/// `(tok_len, byte_len)` in strictly ascending order of `tok_len` for every
/// token boundary whose decoded output matches `payload[..byte_len]`.
fn match_inkling2_cand_prefix(
    tokenizer: &Tokenizer,
    cand: &[u32],
    payload: &str,
    need_offsets: bool,
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let mut ds = tokenizer.decode_stream(false);
    let mut matched_bytes = 0usize;
    let mut clean_splits: Vec<(usize, usize)> = Vec::new();
    let mut offsets: Vec<(usize, usize)> = if need_offsets {
        Vec::with_capacity(cand.len())
    } else {
        Vec::new()
    };
    let mut pending_start: Option<usize> = None;

    for (idx, &tid) in cand.iter().enumerate() {
        match ds.step(tid) {
            Ok(Some(piece)) => {
                if !payload.as_bytes()[matched_bytes..].starts_with(piece.as_bytes()) {
                    break;
                }
                let start = matched_bytes;
                matched_bytes += piece.len();
                let end = matched_bytes;
                if need_offsets {
                    if let Some(ps) = pending_start.take() {
                        for slot in &mut offsets[ps..idx] {
                            *slot = (start, end);
                        }
                    }
                    offsets.push((start, end));
                } else {
                    pending_start = None;
                }
                if !piece.is_empty() && !piece.ends_with('\u{FFFD}') {
                    clean_splits.push((idx + 1, end));
                }
                if matched_bytes == payload.len() {
                    break;
                }
            }
            Ok(None) => {
                if need_offsets {
                    offsets.push((matched_bytes, matched_bytes));
                }
                if pending_start.is_none() {
                    pending_start = Some(idx);
                }
            }
            Err(_) => {
                let Ok(prefix_decoded) = tokenizer.decode(&cand[..=idx], false) else {
                    break;
                };
                if prefix_decoded.len() < matched_bytes
                    || !prefix_decoded
                        .as_bytes()
                        .starts_with(&payload.as_bytes()[..matched_bytes])
                {
                    break;
                }
                if prefix_decoded.ends_with('\u{FFFD}') {
                    break;
                }
                let piece = &prefix_decoded[matched_bytes..];
                if !payload.as_bytes()[matched_bytes..].starts_with(piece.as_bytes()) {
                    break;
                }
                let start = matched_bytes;
                matched_bytes += piece.len();
                let end = matched_bytes;
                if need_offsets {
                    if let Some(ps) = pending_start.take() {
                        for slot in &mut offsets[ps..idx] {
                            *slot = (start, end);
                        }
                    }
                    offsets.push((start, end));
                } else {
                    pending_start = None;
                }
                if !piece.is_empty() {
                    clean_splits.push((idx + 1, end));
                }
                if matched_bytes == payload.len() {
                    break;
                }
                ds = tokenizer.decode_stream(false);
                let _ = ds.step(tid);
            }
        }
    }

    (clean_splits, offsets)
}

/// Cheaply compute the [`HEADER_HASH_BYTES`]-byte prefix hash of `tokens`
/// without decoding the full prompt at startup.
///
/// Returns `None` if the full token sequence decodes to fewer than
/// [`HEADER_HASH_BYTES`] bytes (or cannot reach the safety margin within
/// [`MAX_SEEDED_HEADER_PREFIX_TOKENS`] tokens), in which case the entry
/// matches any lookup on the same `cache_salt` and materializes lazily once.
fn compute_seeded_header_hash(tokenizer: &Tokenizer, tokens: &[u32]) -> Option<u64> {
    const MARGIN_BYTES: usize = 16;
    let mut prefix_len = tokens.len().min(HEADER_HASH_BYTES);
    loop {
        let decoded = tokenizer.decode(&tokens[..prefix_len], false).ok()?;
        if decoded.len() >= HEADER_HASH_BYTES
            && (prefix_len == tokens.len() || decoded.len() >= HEADER_HASH_BYTES + MARGIN_BYTES)
        {
            return Some(hash_bytes(&decoded.as_bytes()[..HEADER_HASH_BYTES]));
        }
        if prefix_len >= tokens.len() {
            return None;
        }
        let next_len = prefix_len
            .saturating_mul(2)
            .min(tokens.len())
            .min(MAX_SEEDED_HEADER_PREFIX_TOKENS);
        if next_len <= prefix_len {
            return None;
        }
        prefix_len = next_len;
    }
}

#[cfg(test)]
thread_local! {
    static SEED_FULL_MATERIALIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SEED_STREAM_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns `true` when `tokenizer`'s decoder is pure `ByteLevel`, whose
/// `decode_chain` concatenates independent per-token byte mappings and applies
/// `String::from_utf8_lossy` with zero positional or leading-space state once
/// pending UTF-8 bytes are flushed (`!decoded.ends_with('\u{FFFD}')`).
fn is_context_free_byte_level_decoder(tokenizer: &Tokenizer) -> bool {
    matches!(
        tokenizer.get_decoder(),
        Some(tokenizers::decoders::DecoderWrapper::ByteLevel(_))
    )
}

fn token_lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Result of streaming prefix scoring against `full_text` without allocating
/// full decoded text, per-token offsets, or `clean_split` vectors.
struct SeedPrefixScore {
    lcp_bytes: usize,
    verified_clean_toks: usize,
    verified_clean_bytes: usize,
}

/// Stream-score `seed_tokens` against `full_text` using `DecodeStream(false)`,
/// stopping at the first diverging UTF-8 byte without building `decoded_text`,
/// `offsets`, or `clean_split`.
///
/// When `skip_toks > 0`, the caller must have already verified that
/// `is_context_free_byte_level_decoder(tokenizer)` is true and that
/// `tokenizer.decode(&seed_tokens[..skip_toks], false)` equals
/// `&full_text[..start_byte]` with zero pending UTF-8 bytes.
fn score_seed_prefix_bytes(
    tokenizer: &Tokenizer,
    seed_tokens: &[u32],
    full_text: &str,
    skip_toks: usize,
    start_byte: usize,
) -> SeedPrefixScore {
    if seed_tokens.is_empty() || full_text.is_empty() {
        return SeedPrefixScore {
            lcp_bytes: 0,
            verified_clean_toks: 0,
            verified_clean_bytes: 0,
        };
    }

    let mut matched_bytes = start_byte;
    let mut verified_clean_toks = skip_toks;
    let mut verified_clean_bytes = start_byte;

    if skip_toks >= seed_tokens.len() || matched_bytes >= full_text.len() {
        return SeedPrefixScore {
            lcp_bytes: matched_bytes,
            verified_clean_toks,
            verified_clean_bytes,
        };
    }

    let mut ds = tokenizer.decode_stream(false);
    let mut has_pending = false;
    let mut diverged = false;

    for (rel_idx, &tid) in seed_tokens[skip_toks..].iter().enumerate() {
        let idx = skip_toks + rel_idx;
        #[cfg(test)]
        SEED_STREAM_STEPS.with(|c| c.set(c.get() + 1));
        match ds.step(tid) {
            Ok(Some(piece)) => {
                has_pending = false;
                let remaining = &full_text[matched_bytes..];
                if !remaining.starts_with(piece.as_str()) {
                    matched_bytes += longest_common_utf8_prefix_bytes(remaining, &piece);
                    diverged = true;
                    break;
                }
                matched_bytes += piece.len();
                if !piece.is_empty() && !piece.ends_with('\u{FFFD}') {
                    verified_clean_toks = idx + 1;
                    verified_clean_bytes = matched_bytes;
                }
                if matched_bytes == full_text.len() {
                    break;
                }
            }
            Ok(None) => {
                has_pending = true;
            }
            Err(_) => {
                let Ok(prefix_decoded) = tokenizer.decode(&seed_tokens[..=idx], false) else {
                    diverged = true;
                    break;
                };
                if prefix_decoded.len() < matched_bytes
                    || !prefix_decoded
                        .as_bytes()
                        .starts_with(&full_text.as_bytes()[..matched_bytes])
                {
                    matched_bytes = longest_common_utf8_prefix_bytes(full_text, &prefix_decoded);
                    diverged = true;
                    break;
                }
                if prefix_decoded.ends_with('\u{FFFD}') {
                    has_pending = true;
                    if idx + 1 < seed_tokens.len() {
                        diverged = true;
                        break;
                    }
                } else {
                    let piece = &prefix_decoded[matched_bytes..];
                    let remaining = &full_text[matched_bytes..];
                    if !remaining.starts_with(piece) {
                        matched_bytes += longest_common_utf8_prefix_bytes(remaining, piece);
                        diverged = true;
                        break;
                    }
                    matched_bytes += piece.len();
                    has_pending = false;
                    if !piece.is_empty() {
                        verified_clean_toks = idx + 1;
                        verified_clean_bytes = matched_bytes;
                    }
                    if matched_bytes == full_text.len() {
                        break;
                    }
                    ds = tokenizer.decode_stream(false);
                    let _ = ds.step(tid);
                }
            }
        }
    }

    if !diverged && has_pending && matched_bytes < full_text.len() {
        if is_context_free_byte_level_decoder(tokenizer) {
            if let Ok(tail_decoded) = tokenizer.decode(&seed_tokens[verified_clean_toks..], false) {
                matched_bytes = verified_clean_bytes
                    + longest_common_utf8_prefix_bytes(
                        &full_text[verified_clean_bytes..],
                        &tail_decoded,
                    );
            }
        } else if let Ok(decoded) = tokenizer.decode(seed_tokens, false) {
            matched_bytes = longest_common_utf8_prefix_bytes(full_text, &decoded);
        }
    }

    SeedPrefixScore {
        lcp_bytes: matched_bytes,
        verified_clean_toks,
        verified_clean_bytes,
    }
}

impl Qwen3Tokenizer {
    /// Snapshot the monotonic generation bumped whenever recorded or seeded
    /// turn token histories change (record, seed, or clear).
    pub(crate) fn turn_history_generation(&self) -> u64 {
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .history_gen
    }

    /// Clear this thread's stashed prompt hash slot so pooled worker threads
    /// never retain a dangling `tokens_ptr` across tasks or early exits.
    pub(crate) fn clear_stashed_prompt_hash() {
        LAST_STASHED_PROMPT_HASH.with(|slot| slot.set(None));
    }

    #[cfg(test)]
    pub(crate) fn has_stashed_prompt_hash_for_test() -> bool {
        LAST_STASHED_PROMPT_HASH
            .with(std::cell::Cell::get)
            .is_some()
    }

    fn stash_last_prompt_hash(
        history: &Arc<Mutex<TurnTokenHistory>>,
        tokens: &[u32],
        cache_salt: u64,
        prompt_hash: u64,
    ) {
        if tokens.is_empty() {
            Self::clear_stashed_prompt_hash();
            return;
        }
        let entry = StashedPromptHash {
            history_ptr: Arc::as_ptr(history) as usize,
            tokens_ptr: tokens.as_ptr() as usize,
            tokens_len: tokens.len(),
            cache_salt,
            first_token: tokens[0],
            mid_token: tokens[tokens.len() / 2],
            last_token: tokens[tokens.len() - 1],
            prompt_hash,
        };
        LAST_STASHED_PROMPT_HASH.with(|slot| slot.set(Some(entry)));
    }

    fn take_stashed_prompt_hash(
        history: &Arc<Mutex<TurnTokenHistory>>,
        tokens: &[u32],
        cache_salt: u64,
    ) -> Option<u64> {
        let stashed = LAST_STASHED_PROMPT_HASH.with(std::cell::Cell::take)?;
        if tokens.is_empty() {
            return None;
        }
        if stashed.history_ptr == Arc::as_ptr(history) as usize
            && stashed.tokens_ptr == tokens.as_ptr() as usize
            && stashed.tokens_len == tokens.len()
            && stashed.cache_salt == cache_salt
            && stashed.first_token == tokens[0]
            && stashed.mid_token == tokens[tokens.len() / 2]
            && stashed.last_token == tokens[tokens.len() - 1]
        {
            debug_assert_eq!(stashed.prompt_hash, hash_tokens(tokens));
            Some(stashed.prompt_hash)
        } else {
            None
        }
    }
    /// Clear all stored multi-turn token histories and pending prompts (called
    /// on explicit `ChatCmd::ResetCaches` / `ResetScope::Command`).
    pub(crate) fn clear_turn_token_history(&self) {
        let history_ptr = Arc::as_ptr(&self.turn_history) as usize;
        LAST_STASHED_PROMPT_HASH.with(|slot| {
            if slot.get().is_some_and(|s| s.history_ptr == history_ptr) {
                slot.set(None);
            }
        });
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Seed [`TurnTokenHistory`] with an adopted persistent SSD state anchor's
    /// exact token sequence so follow-up turns after a cold process restart
    /// preserve split BPE tokenizations and hit the intact SSD anchor.
    ///
    /// - **Inkling2** (`is_inkling2 == true`): records `(cache_salt, tokens)`
    ///   directly in `inkling2_entries` (zero startup decode cost).
    /// - **Jinja** (`is_inkling2 == false`): stores a bounded lazy entry keyed
    ///   by `(cache_salt, header_hash)` (decoding only a tiny prefix at startup)
    ///   and materializes full per-token UTF-8 offsets on first matching lookup
    ///   in [`Self::encode_prompt_with_history`].
    pub(crate) fn seed_adopted_turn_tokens(
        &self,
        cache_salt: u64,
        tokens: &[u32],
        is_inkling2: bool,
    ) {
        if tokens.is_empty() {
            return;
        }
        if is_inkling2 {
            let approx_bytes = std::mem::size_of_val(tokens);
            self.turn_history
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert_inkling2(Inkling2TurnEntry {
                    cache_salt,
                    tokens: tokens.to_vec(),
                    approx_bytes,
                    access_seq: 0,
                });
            return;
        }
        let approx_bytes = std::mem::size_of_val(tokens);
        if approx_bytes > MAX_SEEDED_JINJA_BYTES {
            return;
        }
        let header_hash = compute_seeded_header_hash(&self.tokenizer, tokens);
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert_seeded_jinja(SeededAdoptedJinjaEntry {
                seed_id: 0,
                cache_salt,
                header_hash,
                tokens: Arc::from(tokens),
                approx_bytes,
            });
    }

    #[cfg(test)]
    pub(crate) fn seeded_jinja_len_for_test(&self) -> usize {
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .seeded_jinja_entries
            .len()
    }

    #[cfg(test)]
    pub(crate) fn jinja_entries_len_for_test(&self) -> usize {
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .jinja_entries
            .len()
    }

    #[cfg(test)]
    pub(crate) fn set_max_history_bytes_for_test(&self, max_bytes: Option<usize>) {
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .max_history_bytes_override = max_bytes;
    }

    /// Encode a rendered Jinja prompt with optional multi-turn BPE drift
    /// prevention.
    ///
    /// - When `cache_salt` is `None` (one-shot renders, `preserve_thinking ==
    ///   false`, or `add_generation_prompt == false`), bypasses
    ///   [`TurnTokenHistory`] completely (no reads, no writes).
    /// - When `cache_salt` is `Some(salt)`, attempts to splice previously
    ///   generated token IDs for `salt` across matching prefix spans, returns
    ///   both the resulting token IDs and aligned per-token UTF-8 byte offsets,
    ///   and stashes the prompt in `pending_prompts` so turn completion can
    ///   record the next entry.
    pub(crate) fn encode_prompt_with_history(
        &self,
        full_text: &str,
        cache_salt: Option<u64>,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        Self::clear_stashed_prompt_hash();
        let Some(salt) = cache_salt else {
            let encoding = Self::encode_internal(&self.tokenizer, full_text, Some(false))?;
            return Ok((encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()));
        };

        let query_header = (full_text.len() >= HEADER_HASH_BYTES)
            .then(|| hash_bytes(&full_text.as_bytes()[..HEADER_HASH_BYTES]));
        let (initial_existing, matched_seeds, clear_gen) = {
            let mut guard = self.turn_history.lock().unwrap_or_else(|e| e.into_inner());
            let existing = guard.find_best_jinja_candidate(salt, full_text);
            if existing
                .as_ref()
                .is_some_and(|&(_, lcp)| lcp == full_text.len())
            {
                (existing, Vec::new(), guard.clear_gen)
            } else {
                let (seed_gen, matched) = guard.matching_seeded_jinja(salt, query_header);
                (existing, matched, seed_gen)
            }
        };

        let candidate = if !matched_seeds.is_empty() {
            let initial_existing_lcp = initial_existing.as_ref().map_or(0, |&(_, lcp)| lcp);
            let byte_level_fast = is_context_free_byte_level_decoder(&self.tokenizer);
            let mut verified_ref_cache: HashMap<usize, bool> = HashMap::new();
            let mut verified_prefixes: Vec<(&[u32], usize, usize)> = Vec::new();
            let mut winning_candidates: Vec<(usize, usize, usize)> = Vec::new();

            for (idx, seeded) in matched_seeds.iter().enumerate() {
                let mut skip_toks = 0usize;
                let mut start_byte = 0usize;

                if byte_level_fast {
                    if let Some((ref existing_entry, existing_lcp)) = initial_existing {
                        let max_t = token_lcp(&seeded.tokens, &existing_entry.tokens)
                            .min(existing_entry.offsets.len())
                            .min(existing_entry.clean_split.len());
                        let mut i = max_t;
                        while i > 0
                            && !(existing_entry.clean_split[i - 1]
                                && (existing_entry.offsets[i - 1].1 as usize) <= existing_lcp)
                        {
                            i -= 1;
                        }
                        if i > 0 {
                            let cand_start = existing_entry.offsets[i - 1].1 as usize;
                            let verified = *verified_ref_cache.entry(i).or_insert_with(|| {
                                cand_start <= full_text.len()
                                    && full_text.is_char_boundary(cand_start)
                                    && self
                                        .tokenizer
                                        .decode(&existing_entry.tokens[..i], false)
                                        .ok()
                                        .is_some_and(|decoded| {
                                            decoded.as_bytes()
                                                == &full_text.as_bytes()[..cand_start]
                                                && !decoded.ends_with('\u{FFFD}')
                                        })
                            });
                            if verified {
                                skip_toks = i;
                                start_byte = cand_start;
                            }
                        }
                    }

                    for &(v_tokens, v_toks, v_bytes) in &verified_prefixes {
                        if v_toks > skip_toks
                            && seeded.tokens.len() >= v_toks
                            && seeded.tokens[..v_toks] == v_tokens[..v_toks]
                        {
                            skip_toks = v_toks;
                            start_byte = v_bytes;
                        }
                    }
                }

                let score = score_seed_prefix_bytes(
                    &self.tokenizer,
                    &seeded.tokens,
                    full_text,
                    skip_toks,
                    start_byte,
                );
                if byte_level_fast
                    && score.verified_clean_toks > skip_toks
                    && verified_prefixes.len() < 8
                    && !verified_prefixes.iter().any(|&(vt, vn, _)| {
                        vn == score.verified_clean_toks
                            && vt[..vn] == seeded.tokens[..score.verified_clean_toks]
                    })
                {
                    verified_prefixes.push((
                        &seeded.tokens,
                        score.verified_clean_toks,
                        score.verified_clean_bytes,
                    ));
                }
                if score.lcp_bytes > initial_existing_lcp {
                    winning_candidates.push((score.lcp_bytes, seeded.tokens.len(), idx));
                }
            }

            if winning_candidates.is_empty() {
                initial_existing
            } else {
                // Highest `(lcp_bytes, tokens.len(), idx)` first, matching the
                // newest-wins tie-break when two seeds achieve equal `(lcp, len)`.
                winning_candidates.sort_unstable_by(|a, b| b.cmp(a));
                let mut best_seed: Option<(u64, JinjaTurnEntry, usize)> = None;
                for (_, _, idx) in winning_candidates {
                    let seeded = &matched_seeds[idx];
                    #[cfg(test)]
                    SEED_FULL_MATERIALIZATIONS.with(|c| c.set(c.get() + 1));
                    let Some((decoded_text, offsets, clean_split)) =
                        decode_generated_with_offsets(&self.tokenizer, 0, &seeded.tokens)
                    else {
                        continue;
                    };
                    let lcp_bytes = longest_common_utf8_prefix_bytes(full_text, &decoded_text);
                    if lcp_bytes <= initial_existing_lcp {
                        continue;
                    }
                    let header_hash = (decoded_text.len() >= HEADER_HASH_BYTES)
                        .then(|| hash_bytes(&decoded_text.as_bytes()[..HEADER_HASH_BYTES]));
                    let approx_bytes = decoded_text.len()
                        + seeded.tokens.len() * std::mem::size_of::<u32>()
                        + offsets.len() * (2 * std::mem::size_of::<u32>())
                        + clean_split.len();
                    best_seed = Some((
                        seeded.seed_id,
                        JinjaTurnEntry {
                            cache_salt: seeded.cache_salt,
                            header_hash,
                            full_text: decoded_text,
                            first_gen_byte: 0,
                            tokens: seeded.tokens.to_vec(),
                            offsets,
                            clean_split,
                            approx_bytes,
                            access_seq: 0,
                        },
                        lcp_bytes,
                    ));
                    break;
                }

                let mut guard = self.turn_history.lock().unwrap_or_else(|e| e.into_inner());
                let existing = guard.find_best_jinja_candidate(salt, full_text);
                if let Some((win_seed_id, win_entry, win_lcp)) = best_seed
                    && guard.clear_gen == clear_gen
                    && existing
                        .as_ref()
                        .is_none_or(|&(_, existing_lcp)| win_lcp > existing_lcp)
                {
                    guard.remove_seeded_jinja_by_id(win_seed_id);
                    let win_arc = guard.insert_jinja(win_entry);
                    Some((win_arc, win_lcp))
                } else {
                    existing
                }
            }
        } else {
            initial_existing
        };

        if let Some((entry, lcp_bytes)) = candidate
            && let Some(spliced) =
                try_splice_jinja_entry(&self.tokenizer, full_text, &entry, lcp_bytes)?
        {
            if !spliced.offsets_u32.is_empty() && spliced.offsets_u32.len() == spliced.tokens.len()
            {
                let approx_bytes =
                    full_text.len() + spliced.offsets_u32.len() * 8 + spliced.clean_split.len();
                let prompt_hash = hash_tokens(&spliced.tokens);
                let pending = PendingRenderedPrompt {
                    prompt_hash,
                    cache_salt: salt,
                    text_hash: hash_bytes(full_text.as_bytes()),
                    text: full_text.to_string(),
                    prompt_ids_len: spliced.tokens.len(),
                    offsets: spliced.offsets_u32,
                    clean_split: spliced.clean_split,
                    first_gen_byte: Some(spliced.first_gen_byte.min(full_text.len())),
                    approx_bytes,
                    access_seq: 0,
                };
                self.turn_history
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .stash_pending(pending);
                Self::stash_last_prompt_hash(
                    &self.turn_history,
                    &spliced.tokens,
                    salt,
                    prompt_hash,
                );
            } else {
                LAST_STASHED_PROMPT_HASH.with(|slot| slot.set(None));
            }
            return Ok((spliced.tokens, spliced.offsets_usize));
        }

        // Cold path or seam-guard fail-open: full BPE encode, then stash.
        let encoding = Self::encode_internal(&self.tokenizer, full_text, Some(false))?;
        let tokens = encoding.get_ids().to_vec();
        let offsets_usize = encoding.get_offsets().to_vec();

        if let Some((offsets_u32, clean_split)) =
            offsets_and_clean_split_from_encode(full_text, &offsets_usize, 0)
        {
            let approx_bytes = full_text.len() + offsets_u32.len() * 8 + clean_split.len();
            let prompt_hash = hash_tokens(&tokens);
            let pending = PendingRenderedPrompt {
                prompt_hash,
                cache_salt: salt,
                text_hash: hash_bytes(full_text.as_bytes()),
                text: full_text.to_string(),
                prompt_ids_len: tokens.len(),
                offsets: offsets_u32,
                clean_split,
                first_gen_byte: None,
                approx_bytes,
                access_seq: 0,
            };
            self.turn_history
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .stash_pending(pending);
            Self::stash_last_prompt_hash(&self.turn_history, &tokens, salt, prompt_hash);
        } else {
            LAST_STASHED_PROMPT_HASH.with(|slot| slot.set(None));
        }

        Ok((tokens, offsets_usize))
    }

    /// Pin a rendered prompt for an admitted in-flight turn so later renders
    /// cannot evict its metadata while this turn is queued, prefilling, or
    /// decoding. Dropping the returned [`PendingPromptPin`] releases the pin.
    pub(crate) fn pin_pending_prompt(
        &self,
        cache_salt: u64,
        logical_prompt_tokens: &[u32],
    ) -> Option<PendingPromptPin> {
        if logical_prompt_tokens.is_empty() {
            Self::clear_stashed_prompt_hash();
            return None;
        }
        let prompt_hash =
            Self::take_stashed_prompt_hash(&self.turn_history, logical_prompt_tokens, cache_salt)
                .unwrap_or_else(|| hash_tokens(logical_prompt_tokens));
        let key = self
            .turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pin_from_pending(prompt_hash, cache_salt, logical_prompt_tokens.len())?;
        Some(PendingPromptPin {
            history: Arc::clone(&self.turn_history),
            key,
        })
    }

    /// Reconstruct prompt metadata from `prompt_tokens` by reusing the longest
    /// recorded [`JinjaTurnEntry`] prefix for `cache_salt` and decoding any
    /// remaining tail with `DecodeStream(false)`.
    fn reconstruct_prompt_metadata(
        &self,
        cache_salt: u64,
        prompt_tokens: &[u32],
        preferred_text: Option<&str>,
    ) -> Option<PendingRenderedPrompt> {
        if prompt_tokens.is_empty() {
            return None;
        }
        let prior = self
            .turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .find_longest_jinja_token_prefix(cache_salt, prompt_tokens, preferred_text);

        let (mut text, mut offsets, mut clean_split, first_gen_byte, matched_len) =
            if let Some(entry) = prior {
                (
                    entry.full_text.clone(),
                    entry.offsets.clone(),
                    entry.clean_split.clone(),
                    Some(entry.first_gen_byte),
                    entry.tokens.len(),
                )
            } else {
                (
                    String::new(),
                    Vec::with_capacity(prompt_tokens.len()),
                    Vec::with_capacity(prompt_tokens.len()),
                    None,
                    0,
                )
            };

        if matched_len < prompt_tokens.len() {
            let (tail_text, tail_offsets, tail_clean) = decode_generated_with_offsets(
                &self.tokenizer,
                text.len(),
                &prompt_tokens[matched_len..],
            )?;
            text.push_str(&tail_text);
            offsets.extend_from_slice(&tail_offsets);
            clean_split.extend_from_slice(&tail_clean);
        }

        if offsets.len() != prompt_tokens.len() || clean_split.len() != prompt_tokens.len() {
            return None;
        }
        let approx_bytes = text.len() + offsets.len() * 8 + clean_split.len();
        let text_hash = hash_bytes(text.as_bytes());
        Some(PendingRenderedPrompt {
            prompt_hash: hash_tokens(prompt_tokens),
            cache_salt,
            text_hash,
            text,
            prompt_ids_len: prompt_tokens.len(),
            offsets,
            clean_split,
            first_gen_byte,
            approx_bytes,
            access_seq: 0,
        })
    }

    /// Register and pin exact prompt provenance for an admitted live
    /// continuation (`cached_comparison_tokens ++ suffix_tokens`) so turn
    /// completion records the executed logical IDs even when continuation
    /// tokens differ from the freshly rendered `full_tokens`.
    pub(crate) fn register_and_pin_continuation_prompt(
        &self,
        cache_salt: u64,
        full_tokens: &[u32],
        cached_comparison_tokens: &[u32],
        suffix_text: &str,
        suffix_tokens: &[u32],
        continuation_comparison_tokens: &[u32],
    ) -> Option<PendingPromptPin> {
        if continuation_comparison_tokens.is_empty()
            || continuation_comparison_tokens.len()
                != cached_comparison_tokens
                    .len()
                    .saturating_add(suffix_tokens.len())
            || !continuation_comparison_tokens.starts_with(cached_comparison_tokens)
            || !continuation_comparison_tokens.ends_with(suffix_tokens)
        {
            return None;
        }

        // Consume this turn's freshly rendered `full_tokens` entry from
        // `pending_prompts` once so it never lingers in the transient stash
        // (even on budget refusal) and so its raw Unicode spelling is preserved.
        let own_full_pending = if !full_tokens.is_empty() {
            let full_hash =
                Self::take_stashed_prompt_hash(&self.turn_history, full_tokens, cache_salt)
                    .unwrap_or_else(|| hash_tokens(full_tokens));
            self.turn_history
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_pending(full_hash, cache_salt, full_tokens.len())
        } else {
            None
        };

        // Fast path: when the executed continuation IDs equal `full_tokens` and
        // we consumed our own pending render, pin it directly (respecting the
        // active budget strictly without falling back to lossy decode).
        if continuation_comparison_tokens == full_tokens
            && let Some(entry) = own_full_pending
        {
            let key = self
                .turn_history
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pin_direct_arc(entry)?;
            return Some(PendingPromptPin {
                history: Arc::clone(&self.turn_history),
                key,
            });
        }

        let preferred_text = own_full_pending.as_ref().map(|p| p.text.as_str());

        let (mut text, mut offsets, mut clean_split, first_gen_byte) =
            if cached_comparison_tokens.is_empty() {
                (String::new(), Vec::new(), Vec::new(), None)
            } else {
                let prefix = self.reconstruct_prompt_metadata(
                    cache_salt,
                    cached_comparison_tokens,
                    preferred_text,
                )?;
                (
                    prefix.text,
                    prefix.offsets,
                    prefix.clean_split,
                    prefix.first_gen_byte,
                )
            };

        if !suffix_text.is_empty() || !suffix_tokens.is_empty() {
            let decoded_suffix_enc =
                Self::encode_internal(&self.tokenizer, suffix_text, Some(false)).ok()?;
            if decoded_suffix_enc.get_ids() != suffix_tokens {
                return None;
            }
            // Recover raw suffix spelling (e.g. NFD in the newly appended user
            // message) from this request's own `full_tokens` render whenever it
            // maps cleanly back onto `suffix_tokens`.
            let raw_suffix = own_full_pending.as_deref().and_then(|own| {
                self.resolve_raw_continuation_suffix(
                    own,
                    full_tokens,
                    suffix_text,
                    suffix_tokens,
                    &decoded_suffix_enc,
                )
            });
            let (chosen_text, chosen_enc): (&str, &tokenizers::Encoding) = match raw_suffix.as_ref()
            {
                Some((raw_text, raw_enc)) => (raw_text.as_str(), raw_enc),
                None => (suffix_text, &decoded_suffix_enc),
            };
            let (suffix_u32, suffix_clean) = offsets_and_clean_split_from_encode(
                chosen_text,
                chosen_enc.get_offsets(),
                text.len(),
            )?;
            text.push_str(chosen_text);
            offsets.extend_from_slice(&suffix_u32);
            clean_split.extend_from_slice(&suffix_clean);
        }

        if offsets.len() != continuation_comparison_tokens.len()
            || clean_split.len() != continuation_comparison_tokens.len()
        {
            return None;
        }

        let approx_bytes = text.len() + offsets.len() * 8 + clean_split.len();
        let text_hash = hash_bytes(text.as_bytes());
        let pending = PendingRenderedPrompt {
            prompt_hash: hash_tokens(continuation_comparison_tokens),
            cache_salt,
            text_hash,
            text,
            prompt_ids_len: continuation_comparison_tokens.len(),
            offsets,
            clean_split,
            first_gen_byte,
            approx_bytes,
            access_seq: 0,
        };
        let key = self
            .turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pin_direct(pending)?;
        Some(PendingPromptPin {
            history: Arc::clone(&self.turn_history),
            key,
        })
    }

    /// Recover the request's raw suffix spelling (e.g. NFD `"Cafe\u{0301}"` in
    /// the newly appended user message) from `own` when a live continuation's
    /// token sequence diverged from `full_tokens`.
    ///
    /// Returns `Some((raw_suffix_text, raw_suffix_encoding))` only when the
    /// recovered raw suffix re-encodes to the exact executed `suffix_tokens`.
    fn resolve_raw_continuation_suffix(
        &self,
        own: &PendingRenderedPrompt,
        full_tokens: &[u32],
        suffix_text: &str,
        suffix_tokens: &[u32],
        decoded_suffix_enc: &tokenizers::Encoding,
    ) -> Option<(String, tokenizers::Encoding)> {
        if suffix_tokens.is_empty()
            || own.offsets.len() != full_tokens.len()
            || own.clean_split.len() != full_tokens.len()
        {
            return None;
        }

        // Both `full_tokens` and the continuation terminate at the exact same
        // prompt end, so matching trailing tokens backward aligns the newly
        // appended suffix back into `own.text`.
        let max_tail = full_tokens.len().min(suffix_tokens.len());
        let mut common_tail = 0usize;
        while common_tail < max_tail
            && full_tokens[full_tokens.len() - 1 - common_tail]
                == suffix_tokens[suffix_tokens.len() - 1 - common_tail]
        {
            common_tail += 1;
        }
        if common_tail == 0 {
            return None;
        }

        let min_tail = common_tail.saturating_sub(4).max(1);
        for tail in (min_tail..=common_tail).rev() {
            let raw_start_tok = full_tokens.len() - tail;
            if raw_start_tok > 0 && !own.clean_split[raw_start_tok - 1] {
                continue;
            }
            let prev_end = if raw_start_tok > 0 {
                own.offsets[raw_start_tok - 1].1 as usize
            } else {
                0
            };
            let raw_start_byte = if own.offsets[raw_start_tok] != (0, 0) {
                let start = own.offsets[raw_start_tok].0 as usize;
                if start < prev_end {
                    continue;
                }
                start
            } else {
                prev_end
            };
            if raw_start_byte > own.text.len() || !own.text.is_char_boundary(raw_start_byte) {
                continue;
            }
            let raw_tail = &own.text[raw_start_byte..];

            let cand_text = if tail == suffix_tokens.len() {
                raw_tail.to_string()
            } else {
                let seam_toks = suffix_tokens.len() - tail;
                let dec_offs = decoded_suffix_enc.get_offsets();
                if seam_toks >= dec_offs.len() {
                    continue;
                }
                let seam_byte = dec_offs[seam_toks - 1].1;
                if seam_byte > suffix_text.len() || !suffix_text.is_char_boundary(seam_byte) {
                    continue;
                }
                let mut combined = String::with_capacity(seam_byte + raw_tail.len());
                combined.push_str(&suffix_text[..seam_byte]);
                combined.push_str(raw_tail);
                combined
            };

            let Ok(cand_enc) =
                Self::encode_internal(&self.tokenizer, cand_text.as_str(), Some(false))
            else {
                continue;
            };
            if cand_enc.get_ids() == suffix_tokens {
                return Some((cand_text, cand_enc));
            }
        }
        None
    }

    /// Record a completed turn's prompt + generated body into [`TurnTokenHistory`].
    ///
    /// Trailing EOS is stripped **only** when `pre_finalize_finish_reason == "stop"`
    /// and the final generated token matches `eos_id` or `extra_eos_ids` (so
    /// `"tool_calls"` promoted from `"stop"` strips EOS, while `"length"` and
    /// `"cancelled"` preserve all generated tokens).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_turn_token_history(
        &self,
        cache_salt: u64,
        logical_prompt_tokens: &[u32],
        generated_tokens: &[u32],
        pre_finalize_finish_reason: &str,
        eos_id: u32,
        extra_eos_ids: &[u32],
        is_inkling2: bool,
    ) {
        self.record_turn_token_history_with_pin(
            cache_salt,
            logical_prompt_tokens,
            generated_tokens,
            pre_finalize_finish_reason,
            eos_id,
            extra_eos_ids,
            is_inkling2,
            TurnHistoryPin::Ambient,
        );
    }

    /// Variant of [`Self::record_turn_token_history`] that binds completion to
    /// the admitting turn's exact [`TurnHistoryPin`] disposition, preventing
    /// any cross-owner borrowing between concurrent same-salt renders whose
    /// prompts normalize to identical token IDs (e.g. NFC vs NFD).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_turn_token_history_with_pin(
        &self,
        cache_salt: u64,
        logical_prompt_tokens: &[u32],
        generated_tokens: &[u32],
        pre_finalize_finish_reason: &str,
        eos_id: u32,
        extra_eos_ids: &[u32],
        is_inkling2: bool,
        pin: TurnHistoryPin<'_>,
    ) {
        if logical_prompt_tokens.is_empty() || generated_tokens.is_empty() {
            return;
        }
        let strip_eos = pre_finalize_finish_reason == "stop"
            && generated_tokens
                .last()
                .is_some_and(|&id| id == eos_id || extra_eos_ids.contains(&id));
        let generated_body = if strip_eos {
            &generated_tokens[..generated_tokens.len() - 1]
        } else {
            generated_tokens
        };
        if generated_body.is_empty() {
            return;
        }

        if is_inkling2 {
            let mut tokens = Vec::with_capacity(logical_prompt_tokens.len() + generated_body.len());
            tokens.extend_from_slice(logical_prompt_tokens);
            tokens.extend_from_slice(generated_body);
            let approx_bytes = tokens.len() * std::mem::size_of::<u32>();
            self.turn_history
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert_inkling2(Inkling2TurnEntry {
                    cache_salt,
                    tokens,
                    approx_bytes,
                    access_seq: 0,
                });
            return;
        }

        let prompt_hash = hash_tokens(logical_prompt_tokens);
        let history_ptr = Arc::as_ptr(&self.turn_history) as usize;
        let effective_pin_key: Option<PendingKey> = match pin {
            TurnHistoryPin::Pinned(p) => {
                if !Arc::ptr_eq(&p.history, &self.turn_history) {
                    return;
                }
                Some(p.key)
            }
            TurnHistoryPin::Refused => return,
            TurnHistoryPin::Ambient => match ACTIVE_PIN_SCOPE.with(|cell| cell.get()) {
                Some(ScopePinState::Pinned {
                    history_ptr: scope_ptr,
                    key,
                }) if scope_ptr == history_ptr => Some(key),
                Some(ScopePinState::Refused {
                    history_ptr: scope_ptr,
                }) if scope_ptr == history_ptr => return,
                _ => None,
            },
        };

        let pending: Arc<PendingRenderedPrompt> = if let Some(key) = effective_pin_key {
            if key.0 != prompt_hash || key.1 != cache_salt || key.2 != logical_prompt_tokens.len() {
                return;
            }
            let guard = self.turn_history.lock().unwrap_or_else(|e| e.into_inner());
            let Some(exact) = guard.get_active_exact(key) else {
                return;
            };
            exact
        } else {
            let (unpinned, has_active_peer) = {
                let guard = self.turn_history.lock().unwrap_or_else(|e| e.into_inner());
                (
                    guard.get_unpinned_pending(
                        prompt_hash,
                        cache_salt,
                        logical_prompt_tokens.len(),
                    ),
                    guard.has_active_match(prompt_hash, cache_salt, logical_prompt_tokens.len()),
                )
            };
            if let Some(entry) = unpinned {
                entry
            } else if has_active_peer {
                // Never guess or borrow an active peer's prompt metadata when
                // a token-equivalent peer is currently in flight on this salt.
                return;
            } else {
                let Some(reconstructed) =
                    self.reconstruct_prompt_metadata(cache_salt, logical_prompt_tokens, None)
                else {
                    return;
                };
                Arc::new(reconstructed)
            }
        };

        let Some((gen_text, gen_offsets, gen_clean)) =
            decode_generated_with_offsets(&self.tokenizer, pending.text.len(), generated_body)
        else {
            return;
        };

        let mut tokens = Vec::with_capacity(logical_prompt_tokens.len() + generated_body.len());
        tokens.extend_from_slice(logical_prompt_tokens);
        tokens.extend_from_slice(generated_body);

        let mut full_text = String::with_capacity(pending.text.len() + gen_text.len());
        full_text.push_str(&pending.text);
        full_text.push_str(&gen_text);

        // If the tokenizer's normalizer alters how `pending.text` normalizes
        // once followed by `gen_text` (e.g. right `Strip` stripping a trailing
        // newline at the end of Turn 1's generation prompt that becomes interior
        // on Turn 2), skip recording so Turn 2 falls back to cold encoding.
        if normalizer_alters_prefix_join(&self.tokenizer, &full_text, pending.text.len()) {
            return;
        }

        let first_gen_byte = pending
            .first_gen_byte
            .map_or(pending.text.len(), |prev| prev.min(pending.text.len()));
        let header_hash = (first_gen_byte >= HEADER_HASH_BYTES)
            .then(|| hash_bytes(&full_text.as_bytes()[..HEADER_HASH_BYTES]));

        let mut offsets = Vec::with_capacity(pending.offsets.len() + gen_offsets.len());
        offsets.extend_from_slice(&pending.offsets);
        offsets.extend_from_slice(&gen_offsets);

        let mut clean_split = Vec::with_capacity(pending.clean_split.len() + gen_clean.len());
        clean_split.extend_from_slice(&pending.clean_split);
        clean_split.extend_from_slice(&gen_clean);

        let approx_bytes = full_text.len()
            + tokens.len() * std::mem::size_of::<u32>()
            + offsets.len() * (2 * std::mem::size_of::<u32>())
            + clean_split.len();

        let entry = JinjaTurnEntry {
            cache_salt,
            header_hash,
            full_text,
            first_gen_byte,
            tokens,
            offsets,
            clean_split,
            approx_bytes,
            access_seq: 0,
        };
        let mut guard = self.turn_history.lock().unwrap_or_else(|e| e.into_inner());
        let _ = guard.insert_jinja(entry);
    }

    /// Match a historical Inkling2 assistant block payload against recorded
    /// Inkling2 turns for `cache_salt` whose token prefix equals `emitted_prefix`.
    ///
    /// Preserves Inkling2's literal-text injection-safety guarantee: only
    /// non-added tokens are taken from history, and any unmatched tail is
    /// encoded via [`encode_literal_text_encoding`].
    pub(crate) fn match_inkling2_assistant_block(
        &self,
        cache_salt: u64,
        emitted_prefix: &[u32],
        payload: &str,
        need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>> {
        if payload.is_empty()
            || self.tokenizer.get_truncation().is_some()
            || self.tokenizer.get_padding().is_some()
        {
            return Ok(None);
        }

        let candidates = self
            .turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .matching_inkling2_candidates(cache_salt, emitted_prefix);
        if candidates.is_empty() {
            return Ok(None);
        }

        let added = self
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder();

        let mut best: Option<(
            usize,
            Arc<Inkling2TurnEntry>,
            Vec<u32>,
            Option<Vec<(usize, usize)>>,
        )> = None;

        for entry in candidates {
            let tail = &entry.tokens[emitted_prefix.len()..];
            let non_special_len = tail.iter().take_while(|id| !added.contains_key(id)).count();
            if non_special_len == 0 {
                continue;
            }
            let cand = &tail[..non_special_len];

            // Full exact match: candidate selection MUST NOT depend on `need_offsets`
            // so adding breakpoint hints can never alter replayed token IDs (e.g.
            // when a recorded block ends in an incomplete UTF-8 byte token that batch
            // `decode` maps to U+FFFD while `DecodeStream` buffers it).
            if self
                .tokenizer
                .decode(cand, false)
                .is_ok_and(|decoded| decoded == payload)
            {
                let matched_len = cand.len();
                let offs = if need_offsets {
                    let (clean_splits, cand_offsets) =
                        match_inkling2_cand_prefix(&self.tokenizer, cand, payload, true);
                    // Preserve all verified prefix offsets up to the last clean
                    // `DecodeStream` boundary so earlier valid hints still land
                    // accurately even if the final token is a buffered orphan
                    // UTF-8 byte; hints beyond that boundary are rejected by
                    // `BoundaryIdSink::record_message_hint_offsets`.
                    clean_splits
                        .last()
                        .and_then(|&(verified_toks, verified_bytes)| {
                            (verified_toks > 0
                                && verified_toks <= cand_offsets.len()
                                && verified_bytes > 0)
                                .then(|| cand_offsets[..verified_toks].to_vec())
                        })
                } else {
                    None
                };
                if best.as_ref().is_none_or(|(b, _, _, _)| matched_len >= *b) {
                    best = Some((matched_len, Arc::clone(&entry), cand.to_vec(), offs));
                }
                continue;
            }

            // Full-match-with-offsets or partial-prefix rescue path.
            let (clean_splits, cand_offsets) =
                match_inkling2_cand_prefix(&self.tokenizer, cand, payload, need_offsets);
            if clean_splits.is_empty() {
                continue;
            }

            let &(last_tok_len, last_byte_len) = match clean_splits.last() {
                Some(pair) => pair,
                None => continue,
            };

            if last_byte_len == payload.len() {
                let offs = need_offsets.then(|| cand_offsets[..last_tok_len].to_vec());
                if best.as_ref().is_none_or(|(b, _, _, _)| last_tok_len >= *b) {
                    best = Some((
                        last_tok_len,
                        Arc::clone(&entry),
                        cand[..last_tok_len].to_vec(),
                        offs,
                    ));
                }
                continue;
            }

            // Partial prefix splice: back off past any combining mark / ZWJ or
            // non-commuting normalizer boundary (NFC Hangul Jamo, Strip at an
            // interior space, Prepend on a partial suffix, cross-seam Replace).
            let mut chosen: Option<(usize, usize)> = None;
            let mut norm_checks = 0usize;
            for &(tok_len, byte_len) in clean_splits.iter().rev() {
                if byte_len == 0 || byte_len >= payload.len() || !payload.is_char_boundary(byte_len)
                {
                    continue;
                }
                if starts_with_combining_or_zwj(&payload[byte_len..]) {
                    continue;
                }
                if self.tokenizer.get_normalizer().is_some() {
                    if norm_checks >= 8 {
                        break;
                    }
                    norm_checks += 1;
                    if normalizer_splits_segment(&self.tokenizer, payload, byte_len) {
                        continue;
                    }
                }
                chosen = Some((tok_len, byte_len));
                break;
            }
            let Some((matched_toks, split_byte)) = chosen else {
                continue;
            };

            let suffix_text = &payload[split_byte..];
            let suffix_enc = encode_literal_text_encoding(&self.tokenizer, suffix_text)?;
            let suffix_ids = suffix_enc.get_ids();

            // Guard against spurious Metaspace/SentencePiece leading space on the suffix.
            if let Some(&first_id) = suffix_ids.first()
                && !suffix_text.starts_with(' ')
                && !suffix_text.starts_with('\u{2581}')
                && (self
                    .tokenizer
                    .decode(&[first_id], false)
                    .is_ok_and(|s| s.starts_with(' '))
                    || self
                        .tokenizer
                        .id_to_token(first_id)
                        .is_some_and(|t| t.starts_with('\u{2581}')))
            {
                continue;
            }

            let mut spliced = Vec::with_capacity(matched_toks + suffix_ids.len());
            spliced.extend_from_slice(&cand[..matched_toks]);
            spliced.extend_from_slice(suffix_ids);

            let offs = if need_offsets {
                let suffix_offsets = suffix_enc.get_offsets();
                let mut all_offsets = Vec::with_capacity(spliced.len());
                all_offsets.extend_from_slice(&cand_offsets[..matched_toks]);
                all_offsets.extend(suffix_offsets.iter().map(|&(s, e)| {
                    if s == 0 && e == 0 {
                        (0, 0)
                    } else {
                        (split_byte + s, split_byte + e)
                    }
                }));
                Some(all_offsets)
            } else {
                None
            };

            if best.as_ref().is_none_or(|(b, _, _, _)| matched_toks >= *b) {
                best = Some((matched_toks, Arc::clone(&entry), spliced, offs));
            }
        }

        let Some((_, winner, tokens, offsets)) = best else {
            return Ok(None);
        };
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .touch_inkling2_entry(&winner);
        Ok(Some((tokens, offsets)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::types::{ChatConfig, PrefixBreakpointHint};
    use crate::tokenizer::ChatMessage;
    use tokenizers::AddedToken;
    use tokenizers::decoders::metaspace::Metaspace as MetaspaceDecoder;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::pre_tokenizers::metaspace::{
        Metaspace as MetaspacePreTokenizer, PrependScheme,
    };

    const SIMPLE_CHATML_TEMPLATE: &str = "{%- for message in messages -%}\
<|im_start|>{{ message.role }}\n\
{%- if message.role == 'assistant' and message.get('reasoning_content') and preserve_thinking -%}\
<think>\n{{ message.reasoning_content }}\n</think>\n\n\
{%- endif -%}\
{{ message.content }}<|im_end|>\n\
{%- endfor -%}\
{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }
    }

    /// Encode UTF-8 bytes into ByteLevel alphabet characters so we can declare
    /// exact BPE merges on arbitrary UTF-8 strings (including CJK and `\n\n`).
    fn byte_level_str(s: &str) -> String {
        let mut tok_vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
            .collect();
        let _ = &mut tok_vocab;
        // Use HF's ByteLevel pre-tokenizer on a minimal BPE to get exact byte-level symbols.
        let model: tokenizers::models::bpe::BPE = serde_json::from_str(
            &serde_json::json!({ "type": "BPE", "vocab": tok_vocab, "merges": [] }).to_string(),
        )
        .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
        let enc = tok.encode(s, false).unwrap();
        enc.get_tokens().concat()
    }

    /// Build a ByteLevel BPE tokenizer with explicit BPE merges over UTF-8 pieces.
    ///
    /// Each `(left, right)` in `utf8_merges` registers intermediate single-byte
    /// merges as needed so both `left`, `right`, and `left ++ right` exist as
    /// distinct token IDs where encoding `left ++ right` merges into a single
    /// token while generating `[id(left), id(right)]` stays split.
    fn build_drift_bpe_tokenizer(template: &str, utf8_merges: &[(&str, &str)]) -> Qwen3Tokenizer {
        let mut vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
            .collect();
        let mut next_id = vocab.len();
        let mut merges: Vec<serde_json::Value> = Vec::new();
        let mut seen_merges: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();

        fn ensure_piece(
            piece: &str,
            vocab: &mut serde_json::Map<String, serde_json::Value>,
            merges: &mut Vec<serde_json::Value>,
            seen_merges: &mut std::collections::HashSet<(String, String)>,
            next_id: &mut usize,
        ) -> String {
            let bl = byte_level_str(piece);
            let chars: Vec<String> = bl.chars().map(|c| c.to_string()).collect();
            assert!(!chars.is_empty());
            let mut acc = chars[0].clone();
            for ch in &chars[1..] {
                let merged = format!("{acc}{ch}");
                if seen_merges.insert((acc.clone(), ch.clone())) {
                    if !vocab.contains_key(&merged) {
                        vocab.insert(merged.clone(), serde_json::json!(*next_id));
                        *next_id += 1;
                    }
                    merges.push(serde_json::json!([acc, ch]));
                }
                acc = merged;
            }
            acc
        }

        for &(left, right) in utf8_merges {
            let l_sym = ensure_piece(
                left,
                &mut vocab,
                &mut merges,
                &mut seen_merges,
                &mut next_id,
            );
            let r_sym = ensure_piece(
                right,
                &mut vocab,
                &mut merges,
                &mut seen_merges,
                &mut next_id,
            );
            let combined = format!("{l_sym}{r_sym}");
            if seen_merges.insert((l_sym.clone(), r_sym.clone())) {
                if !vocab.contains_key(&combined) {
                    vocab.insert(combined, serde_json::json!(next_id));
                    next_id += 1;
                }
                merges.push(serde_json::json!([l_sym, r_sym]));
            }
        }

        let model: tokenizers::models::bpe::BPE = serde_json::from_str(
            &serde_json::json!({
                "type": "BPE",
                "vocab": vocab,
                "merges": merges,
            })
            .to_string(),
        )
        .unwrap();

        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
        tok.with_post_processor(Some(ByteLevel::new(false, false, false)));
        tok.with_decoder(Some(ByteLevel::default()));
        tok.add_special_tokens([
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<|endoftext|>", true),
            AddedToken::from("<think>", false),
            AddedToken::from("</think>", false),
        ])
        .unwrap();

        Qwen3Tokenizer::from_tokenizer(tok, Some(template.to_string())).unwrap()
    }

    fn build_metaspace_tokenizer(prepend_scheme: PrependScheme) -> Qwen3Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, tok) in [
            "<unk>",
            "a",
            "b",
            "c",
            "ab",
            "\u{2581}a",
            "\u{2581}b",
            "\u{2581}c",
            "\u{2581}ab",
            "\u{2581}hello",
            "hello",
            "\u{2581}world",
            "world",
            "\u{2581}user",
            "\u{2581}assistant",
            "\n",
            "\u{2581}\n",
            " ",
            "\u{2581}",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*tok).to_string(), serde_json::json!(i));
        }
        let merges = vec![serde_json::json!(["a", "b"])];
        let model: tokenizers::models::bpe::BPE = serde_json::from_str(
            &serde_json::json!({
                "type": "BPE",
                "vocab": vocab,
                "merges": merges,
                "unk_token": "<unk>",
            })
            .to_string(),
        )
        .unwrap();

        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(MetaspacePreTokenizer::new(
            '\u{2581}',
            prepend_scheme,
            true,
        )));
        tok.with_decoder(Some(MetaspaceDecoder::new(
            '\u{2581}',
            prepend_scheme,
            true,
        )));
        tok.add_special_tokens([
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("</think>", false),
        ])
        .unwrap();

        Qwen3Tokenizer::from_tokenizer(tok, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap()
    }

    #[test]
    fn jinja_bpe_drift_preserved_across_turn_start() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), (".", "\n\n")]);
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
        let id_dot = tok.inner().token_to_id(&byte_level_str(".")).unwrap();
        let id_nl2 = tok.inner().token_to_id(&byte_level_str("\n\n")).unwrap();
        let id_dot_nl2 = tok.inner().token_to_id(&byte_level_str(".\n\n")).unwrap();
        let im_end = tok.im_end_id().unwrap();

        // Confirm baseline re-encoding merges both pairs into single tokens.
        assert_eq!(tok.encode_sync("不可", Some(false)).unwrap(), vec![id_buke]);
        assert_eq!(
            tok.encode_sync(".\n\n", Some(false)).unwrap(),
            vec![id_dot_nl2]
        );

        let cfg = ChatConfig {
            cache_salt: Some("tenant-alpha".to_string()),
            ..Default::default()
        };
        let salt = crate::engine::params::cache_salt(cfg.cache_salt.as_deref());

        // Turn 1 render (preserve_thinking = true).
        let t1_msgs = vec![msg("system", "You are helpful."), msg("user", "Explain.")];
        let p1 = tok
            .apply_chat_template_with_config(&t1_msgs, true, &cfg, true)
            .unwrap();

        // Simulate Turn 1 generating split tokens: `['不', '可', '.', '\n\n']` + EOS.
        let gen1 = vec![id_bu, id_ke, id_dot, id_nl2, im_end];
        tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

        // Turn 2 fresh start render with Turn 1's decoded plain-text reply.
        let t2_msgs = vec![
            msg("system", "You are helpful."),
            msg("user", "Explain."),
            msg("assistant", "不可.\n\n"),
            msg("user", "More"),
        ];
        let p2 = tok
            .apply_chat_template_with_config(&t2_msgs, true, &cfg, true)
            .unwrap();
        let (p2_counted, p2_parts) = tok
            .apply_chat_template_counted(&t2_msgs, &cfg, true)
            .unwrap();
        assert_eq!(
            p2_counted, p2,
            "apply_chat_template_counted must preserve spliced BPE-drift tokens"
        );
        assert_eq!(
            p2_parts.expect("counted prompt parts").rendered() as usize,
            p2_counted.len()
        );

        // Prefix must preserve P1 + exact split generated tokens (NOT merged `id_buke`/`id_dot_nl2`).
        let mut expected_prefix = p1.clone();
        expected_prefix.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
        assert!(
            p2.starts_with(&expected_prefix),
            "Turn 2 must preserve Turn 1's exact split BPE token IDs"
        );
        assert!(
            !p2[p1.len()..].contains(&id_buke) && !p2[p1.len()..].contains(&id_dot_nl2),
            "Turn 2 must not merge recorded split pairs"
        );
        // Decoded text must remain byte-identical to a fresh one-shot render.
        let one_shot = tok
            .apply_chat_template_with_config(&t2_msgs, true, &cfg, false)
            .unwrap();
        assert_eq!(
            tok.decode_sync(&p2, false).unwrap(),
            tok.decode_sync(&one_shot, false).unwrap()
        );
    }

    #[test]
    fn multi_turn_chaining_and_branching_preserve_all_split_tokens() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), ("a", "b")]);
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        let id_ab = tok.inner().token_to_id(&byte_level_str("ab")).unwrap();
        let im_end = tok.im_end_id().unwrap();
        assert_eq!(tok.encode_sync("ab", Some(false)).unwrap(), vec![id_ab]);

        let cfg = ChatConfig {
            cache_salt: Some("chain-salt".to_string()),
            ..Default::default()
        };
        let salt = crate::engine::params::cache_salt(cfg.cache_salt.as_deref());

        // Turn 1: generates split `['不', '可']`.
        let t1 = vec![msg("user", "Turn 1")];
        let p1 = tok
            .apply_chat_template_with_config(&t1, true, &cfg, true)
            .unwrap();
        let gen1 = vec![id_bu, id_ke, im_end];
        tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

        // Turn 2: preserves Turn 1 split and generates split `['a', 'b']`.
        let t2 = vec![
            msg("user", "Turn 1"),
            msg("assistant", "不可"),
            msg("user", "Turn 2"),
        ];
        let p2 = tok
            .apply_chat_template_with_config(&t2, true, &cfg, true)
            .unwrap();
        assert_eq!(&p2[..p1.len()], p1.as_slice());
        assert_eq!(&p2[p1.len()..p1.len() + 2], &[id_bu, id_ke]);
        let gen2 = vec![id_a, id_b, im_end];
        tok.record_turn_token_history(salt, &p2, &gen2, "stop", im_end, &[], false);

        // Turn 3: preserves BOTH Turn 1 `['不', '可']` AND Turn 2 `['a', 'b']`.
        let t3 = vec![
            msg("user", "Turn 1"),
            msg("assistant", "不可"),
            msg("user", "Turn 2"),
            msg("assistant", "ab"),
            msg("user", "Turn 3"),
        ];
        let p3 = tok
            .apply_chat_template_with_config(&t3, true, &cfg, true)
            .unwrap();
        let mut expected_t3_prefix = p2.clone();
        expected_t3_prefix.extend_from_slice(&[id_a, id_b]);
        assert!(
            p3.starts_with(&expected_t3_prefix),
            "Turn 3 must preserve both Turn 1 and Turn 2 split tokens"
        );

        // Branching Turn 3' (different user_2) STILL preserves Turn 1's split `['不', '可']`!
        let t3_branch = vec![
            msg("user", "Turn 1"),
            msg("assistant", "不可"),
            msg("user", "Branching user 2"),
        ];
        let p3_branch = tok
            .apply_chat_template_with_config(&t3_branch, true, &cfg, true)
            .unwrap();
        let mut expected_t1 = p1.clone();
        expected_t1.extend_from_slice(&[id_bu, id_ke]);
        assert!(
            p3_branch.starts_with(&expected_t1),
            "Branching Turn 3' must still preserve Turn 1's split tokens"
        );
    }

    #[test]
    fn breakpoint_offsets_stay_aligned_with_spliced_tokens() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let im_end = tok.im_end_id().unwrap();

        let sys_body = "S".repeat(2200);
        let u0_body = "U".repeat(2200);
        let t1 = vec![
            msg("system", &sys_body),
            msg("user", &u0_body),
            msg("user", "Q1"),
        ];
        let cfg = ChatConfig {
            cache_salt: Some("bp-salt".to_string()),
            ..Default::default()
        };
        let salt = crate::engine::params::cache_salt(cfg.cache_salt.as_deref());
        let (p1, bps1) = tok
            .apply_chat_template_with_breakpoints(&t1, true, &cfg, true)
            .unwrap();
        assert_eq!(bps1.len(), 2, "expected [BP1, BP2] on Turn 1");

        // Turn 1 emits 50 split pairs `['不', '可']` -> 100 tokens instead of 50 merged tokens!
        let mut gen1 = Vec::with_capacity(101);
        for _ in 0..50 {
            gen1.push(id_bu);
            gen1.push(id_ke);
        }
        gen1.push(im_end);
        tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

        // Turn 2 adds a long user_3 with an intra-message cache_control hint AFTER Turn 1's reply.
        let reply1 = "不可".repeat(50);
        let u3_prefix = "P".repeat(2200);
        let u3_full = format!("{u3_prefix}tail query");
        let t2 = vec![
            msg("system", &sys_body),
            msg("user", &u0_body),
            msg("user", "Q1"),
            msg("assistant", &reply1),
            msg("user", &u3_full),
        ];
        let cfg_t2 = ChatConfig {
            cache_salt: Some("bp-salt".to_string()),
            prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
                message_index: 4,
                byte_offset: u3_prefix.len() as u32,
                priority: Some(true),
            }]),
            ..Default::default()
        };

        let (p2, bps2) = tok
            .apply_chat_template_with_breakpoints(&t2, true, &cfg_t2, true)
            .unwrap();
        assert_eq!(bps2.len(), 3, "expected [BP1, BP2, post-reply hint]");
        assert_eq!(bps2[0], bps1[0], "BP1 must stay identical");
        assert_eq!(bps2[1], bps1[1], "BP2 must stay identical");

        // Verify the post-reply hint points to the EXACT spliced token right before "tail query"!
        let hint_tok = bps2[2] as usize;
        let decoded_before_hint = tok.decode_sync(&p2[..hint_tok], false).unwrap();
        let decoded_after_hint = tok.decode_sync(&p2[hint_tok..], false).unwrap();
        assert!(
            decoded_before_hint.ends_with(&u3_prefix),
            "spliced prefix up to hint must end exactly at u3_prefix"
        );
        assert!(
            decoded_after_hint.starts_with("tail query"),
            "spliced suffix after hint must start exactly at 'tail query', got: {decoded_after_hint:?}"
        );
        // Confirm the spliced hint token index is +50 larger than the unspliced one-shot index!
        let (_, unspliced_bps) = tok
            .apply_chat_template_with_breakpoints(&t2, true, &cfg_t2, false)
            .unwrap();
        assert_eq!(bps2[2], unspliced_bps[2] + 50);
    }

    #[test]
    fn partial_turn_prefix_rescue_on_mid_reply_divergence() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), ("x", "y")]);
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_x = tok.inner().token_to_id(&byte_level_str("x")).unwrap();
        let id_y = tok.inner().token_to_id(&byte_level_str("y")).unwrap();
        let id_sp = tok.inner().token_to_id(&byte_level_str(" ")).unwrap();
        let im_end = tok.im_end_id().unwrap();

        let cfg = ChatConfig {
            cache_salt: Some("partial".to_string()),
            ..Default::default()
        };
        let salt = crate::engine::params::cache_salt(cfg.cache_salt.as_deref());

        let t1 = vec![msg("user", "Hello")];
        let p1 = tok
            .apply_chat_template_with_config(&t1, true, &cfg, true)
            .unwrap();
        // Turn 1 generates "不可 xy" with split tokens.
        let gen1 = vec![id_bu, id_ke, id_sp, id_x, id_y, im_end];
        tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

        // Turn 2 has a whitespace/text diff mid-reply: "不可\nxy" instead of "不可 xy".
        let t2 = vec![
            msg("user", "Hello"),
            msg("assistant", "不可\nxy"),
            msg("user", "Next"),
        ];
        let p2 = tok
            .apply_chat_template_with_config(&t2, true, &cfg, true)
            .unwrap();

        // Must rescue `[id_bu, id_ke]` before the divergence, then cleanly encode `\nxy...`!
        let mut expected_prefix = p1.clone();
        expected_prefix.extend_from_slice(&[id_bu, id_ke]);
        assert!(p2.starts_with(&expected_prefix));
        let expected_text = tok
            .decode_sync(
                &tok.apply_chat_template_with_config(&t2, true, &cfg, false)
                    .unwrap(),
                false,
            )
            .unwrap();
        assert_eq!(tok.decode_sync(&p2, false).unwrap(), expected_text);
    }

    #[test]
    fn seam_safety_multibyte_combining_added_and_metaspace() {
        // 1. Multi-byte UTF-8 character split across 3 individual byte tokens:
        //    `"不"` is UTF-8 bytes `[0xE4, 0xB8, 0x8D]` (3 separate single-byte tokens).
        let tok_raw = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
        let id_a = tok_raw.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok_raw.inner().token_to_id(&byte_level_str("b")).unwrap();
        let bu_bytes = tok_raw.encode_sync("不", Some(false)).unwrap();
        assert_eq!(bu_bytes.len(), 3, "expected 3 byte-level tokens for '不'");
        let im_end = tok_raw.im_end_id().unwrap();

        let cfg = ChatConfig {
            cache_salt: Some("seam".to_string()),
            ..Default::default()
        };
        let salt = crate::engine::params::cache_salt(cfg.cache_salt.as_deref());
        let p1 = tok_raw
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        // Generate split `['a', 'b']` followed by `"不"` (3 byte tokens) + EOS.
        let mut gen1 = vec![id_a, id_b];
        gen1.extend_from_slice(&bu_bytes);
        gen1.push(im_end);
        tok_raw.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

        // Turn 2 diverges on the 2nd byte of `"不"` -> `"世"` (0xE4 0xB8 0x96 shares first 2 bytes!).
        // LCP in bytes must back off to before `"世"` and NEVER split inside the 3-byte char.
        let t2_utf8 = vec![
            msg("user", "Hi"),
            msg("assistant", "ab世"),
            msg("user", "ok"),
        ];
        let p2_utf8 = tok_raw
            .apply_chat_template_with_config(&t2_utf8, true, &cfg, true)
            .unwrap();
        assert_eq!(&p2_utf8[p1.len()..p1.len() + 2], &[id_a, id_b]);
        let ref_utf8 = tok_raw
            .apply_chat_template_with_config(&t2_utf8, true, &cfg, false)
            .unwrap();
        assert_eq!(
            tok_raw.decode_sync(&p2_utf8, false).unwrap(),
            tok_raw.decode_sync(&ref_utf8, false).unwrap()
        );

        // 2. Combining mark at seam: Turn 1 generates split `['a', 'b']` + `"e"`,
        //    Turn 2 has `"abe\u{0301}"` (combining acute accent right at seam!).
        let id_e = tok_raw.inner().token_to_id(&byte_level_str("e")).unwrap();
        let gen_comb = vec![id_a, id_b, id_e, im_end];
        tok_raw.clear_turn_token_history();
        let p1_c = tok_raw
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        tok_raw.record_turn_token_history(salt, &p1_c, &gen_comb, "stop", im_end, &[], false);
        let t2_comb = vec![
            msg("user", "Hi"),
            msg("assistant", "abe\u{0301}"),
            msg("user", "ok"),
        ];
        let p2_comb = tok_raw
            .apply_chat_template_with_config(&t2_comb, true, &cfg, true)
            .unwrap();
        // Must have backed off before `'e'` (preserving `['a', 'b']`) so `'e'` + `'\u{0301}'` encode together.
        assert_eq!(&p2_comb[p1_c.len()..p1_c.len() + 2], &[id_a, id_b]);
        let ref_comb = tok_raw
            .apply_chat_template_with_config(&t2_comb, true, &cfg, false)
            .unwrap();
        assert_eq!(
            tok_raw.decode_sync(&p2_comb, false).unwrap(),
            tok_raw.decode_sync(&ref_comb, false).unwrap()
        );

        // 3. Added token straddling seam: Turn 1 generates `"ab</thi"` (length cutoff),
        //    Turn 2 completes `"ab</think>done"`. Guard 2 must NOT split mid-`</think>`.
        tok_raw.clear_turn_token_history();
        let p1_add = tok_raw
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        let mut gen_add = vec![id_a, id_b];
        gen_add.extend(tok_raw.encode_sync("</thi", Some(false)).unwrap());
        tok_raw.record_turn_token_history(salt, &p1_add, &gen_add, "length", im_end, &[], false);
        let t2_add = vec![
            msg("user", "Hi"),
            msg("assistant", "ab</think>done"),
            msg("user", "ok"),
        ];
        let p2_add = tok_raw
            .apply_chat_template_with_config(&t2_add, true, &cfg, true)
            .unwrap();
        let think_end_id = tok_raw.think_end_id().unwrap();
        assert_eq!(&p2_add[p1_add.len()..p1_add.len() + 2], &[id_a, id_b]);
        assert!(
            p2_add[p1_add.len()..].contains(&think_end_id),
            "straddling `</think>` must be backed off and encoded as its real added token ID"
        );
        let ref_add = tok_raw
            .apply_chat_template_with_config(&t2_add, true, &cfg, false)
            .unwrap();
        assert_eq!(
            tok_raw.decode_sync(&p2_add, false).unwrap(),
            tok_raw.decode_sync(&ref_add, false).unwrap()
        );

        // 4. Metaspace `prepend_scheme = Always`: splitting `"ab"` -> `"abc"` mid-word would
        //    prepend a spurious `▁` to `"c"` (`▁c` -> `" c"`). Guard 3 must reject the
        //    spurious splice and preserve exact text fidelity.
        let tok_ms = build_metaspace_tokenizer(PrependScheme::Always);
        let ms_im_end = tok_ms.im_end_id().unwrap();
        let ms_a = tok_ms.inner().token_to_id("\u{2581}a").unwrap();
        let ms_b = tok_ms.inner().token_to_id("b").unwrap();
        let p1_ms = tok_ms
            .apply_chat_template_with_config(&[msg("user", "hello")], true, &cfg, true)
            .unwrap();
        tok_ms.record_turn_token_history(
            salt,
            &p1_ms,
            &[ms_a, ms_b, ms_im_end],
            "stop",
            ms_im_end,
            &[],
            false,
        );
        // Diverges mid-word (`"ab"` -> `"abc"`): suffix `"c..."` would encode with spurious `▁c`.
        let t2_ms_mid = vec![
            msg("user", "hello"),
            msg("assistant", "abc"),
            msg("user", "world"),
        ];
        let p2_ms_mid = tok_ms
            .apply_chat_template_with_config(&t2_ms_mid, true, &cfg, true)
            .unwrap();
        let ref_ms_mid = tok_ms
            .apply_chat_template_with_config(&t2_ms_mid, true, &cfg, false)
            .unwrap();
        assert_eq!(
            tok_ms.decode_sync(&p2_ms_mid, false).unwrap(),
            tok_ms.decode_sync(&ref_ms_mid, false).unwrap(),
            "Metaspace mid-word seam must never inject a spurious leading space"
        );

        // Normal Metaspace turn-end seam (`"ab"` followed by added token `<|im_end|>`):
        // MUST splice cleanly and preserve split `[▁a, b]`!
        let t2_ms_ok = vec![
            msg("user", "hello"),
            msg("assistant", "ab"),
            msg("user", "world"),
        ];
        let p2_ms_ok = tok_ms
            .apply_chat_template_with_config(&t2_ms_ok, true, &cfg, true)
            .unwrap();
        assert_eq!(
            &p2_ms_ok[p1_ms.len()..p1_ms.len() + 2],
            &[ms_a, ms_b],
            "Metaspace turn-end seam before added <|im_end|> must preserve split tokens"
        );

        // 5. NFC Hangul Jamo composition across seam (`U+1100` + `U+1161` -> `U+AC00`):
        //    `U+1161` has combining class 0, so combining-mark checks alone would miss it.
        //    `normalizer_crosses_seam` must back off past `U+1100` so the edited reply
        //    produces the exact NFC-composed `U+AC00` tokens while still preserving
        //    earlier split `[id_a, id_b]` before `U+1100`.
        {
            use tokenizers::normalizers::unicode::NFC;

            let base_nfc = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
            let mut raw_nfc = (*base_nfc.inner()).clone();
            raw_nfc.with_normalizer(Some(NFC)).unwrap();
            let tok_nfc =
                Qwen3Tokenizer::from_tokenizer(raw_nfc, Some(SIMPLE_CHATML_TEMPLATE.to_string()))
                    .unwrap();
            let nfc_a = tok_nfc.inner().token_to_id(&byte_level_str("a")).unwrap();
            let nfc_b = tok_nfc.inner().token_to_id(&byte_level_str("b")).unwrap();
            let nfc_im_end = tok_nfc.im_end_id().unwrap();

            let p1_jamo = tok_nfc
                .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
                .unwrap();
            let mut gen_jamo = vec![nfc_a, nfc_b];
            gen_jamo.extend(tok_nfc.encode_sync("\u{1100}", Some(false)).unwrap());
            gen_jamo.push(nfc_im_end);
            tok_nfc.record_turn_token_history(
                salt,
                &p1_jamo,
                &gen_jamo,
                "stop",
                nfc_im_end,
                &[],
                false,
            );

            // Caller extends the recorded reply ending in U+1100 with U+1161.
            let t2_jamo = vec![
                msg("user", "Hi"),
                msg("assistant", "ab\u{1100}\u{1161}"),
                msg("user", "ok"),
            ];
            let p2_jamo = tok_nfc
                .apply_chat_template_with_config(&t2_jamo, true, &cfg, true)
                .unwrap();
            let ref_jamo = tok_nfc
                .apply_chat_template_with_config(&t2_jamo, true, &cfg, false)
                .unwrap();
            assert_eq!(
                &p2_jamo[p1_jamo.len()..p1_jamo.len() + 2],
                &[nfc_a, nfc_b],
                "earlier split [a, b] before U+1100 must still be preserved"
            );
            assert_eq!(
                tok_nfc.decode_sync(&p2_jamo, false).unwrap(),
                tok_nfc.decode_sync(&ref_jamo, false).unwrap(),
                "NFC Hangul Jamo seam must compose U+1100 + U+1161 -> U+AC00 identically to cold render"
            );
            assert!(
                tok_nfc
                    .decode_sync(&p2_jamo, false)
                    .unwrap()
                    .contains('\u{AC00}'),
                "spliced tokens must contain composed Hangul syllable U+AC00"
            );
        }
    }

    #[test]
    fn cache_salt_isolation_clear_and_one_shot_bypass() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
        let im_end = tok.im_end_id().unwrap();

        let cfg_a = ChatConfig {
            cache_salt: Some("tenant-A".to_string()),
            ..Default::default()
        };
        let cfg_b = ChatConfig {
            cache_salt: Some("tenant-B".to_string()),
            ..Default::default()
        };
        let salt_a = crate::engine::params::cache_salt(cfg_a.cache_salt.as_deref());

        let t1 = vec![msg("user", "Hi")];
        let p1_a = tok
            .apply_chat_template_with_config(&t1, true, &cfg_a, true)
            .unwrap();
        tok.record_turn_token_history(
            salt_a,
            &p1_a,
            &[id_bu, id_ke, im_end],
            "stop",
            im_end,
            &[],
            false,
        );

        let t2 = vec![
            msg("user", "Hi"),
            msg("assistant", "不可"),
            msg("user", "Go"),
        ];

        // Tenant B must NEVER see Tenant A's split tokens.
        let p2_b = tok
            .apply_chat_template_with_config(&t2, true, &cfg_b, true)
            .unwrap();
        assert!(
            p2_b[p1_a.len()..].contains(&id_buke),
            "salt B must re-encode cleanly without leaking salt A's split tokens"
        );

        // One-shot render (`preserve_thinking = false`) on Tenant A must NOT read history.
        let p2_oneshot = tok
            .apply_chat_template_with_config(&t2, true, &cfg_a, false)
            .unwrap();
        assert!(
            p2_oneshot[p1_a.len()..].contains(&id_buke),
            "preserve_thinking = false must bypass TurnTokenHistory"
        );

        // Tenant A with `preserve_thinking = true` hits history.
        let p2_a = tok
            .apply_chat_template_with_config(&t2, true, &cfg_a, true)
            .unwrap();
        assert_eq!(&p2_a[p1_a.len()..p1_a.len() + 2], &[id_bu, id_ke]);

        // Clearing history (`ResetScope::Command`) removes Tenant A's entry.
        tok.clear_turn_token_history();
        let p2_a_after_clear = tok
            .apply_chat_template_with_config(&t2, true, &cfg_a, true)
            .unwrap();
        assert!(
            p2_a_after_clear[p1_a.len()..].contains(&id_buke),
            "after clear_turn_token_history(), Turn 2 must re-encode cleanly"
        );
    }

    #[test]
    fn eos_stripping_rules() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        let im_end = tok.im_end_id().unwrap();
        let extra_eos = tok.inner().token_to_id("<|endoftext|>").unwrap();

        let cfg = ChatConfig {
            cache_salt: Some("eos".to_string()),
            ..Default::default()
        };
        let salt = crate::engine::params::cache_salt(cfg.cache_salt.as_deref());
        let t1 = vec![msg("user", "Hi")];

        // 1. "stop" with trailing primary EOS -> strips EOS, preserves [id_a, id_b].
        let p1 = tok
            .apply_chat_template_with_config(&t1, true, &cfg, true)
            .unwrap();
        tok.record_turn_token_history(salt, &p1, &[id_a, id_b, im_end], "stop", im_end, &[], false);
        {
            let guard = tok.turn_history.lock().unwrap();
            let entry = guard.jinja_entries.back().unwrap();
            assert_eq!(&entry.tokens[p1.len()..], &[id_a, id_b]);
        }

        // 2. "stop" (pre-finalize for tool_calls) with trailing extra EOS -> strips extra EOS.
        tok.clear_turn_token_history();
        let p1 = tok
            .apply_chat_template_with_config(&t1, true, &cfg, true)
            .unwrap();
        tok.record_turn_token_history(
            salt,
            &p1,
            &[id_a, id_b, extra_eos],
            "stop",
            im_end,
            &[extra_eos],
            false,
        );
        {
            let guard = tok.turn_history.lock().unwrap();
            let entry = guard.jinja_entries.back().unwrap();
            assert_eq!(&entry.tokens[p1.len()..], &[id_a, id_b]);
        }

        // 3. "length" -> keeps ALL generated tokens (never strips the last token).
        tok.clear_turn_token_history();
        let p1 = tok
            .apply_chat_template_with_config(&t1, true, &cfg, true)
            .unwrap();
        tok.record_turn_token_history(salt, &p1, &[id_a, id_b], "length", im_end, &[], false);
        {
            let guard = tok.turn_history.lock().unwrap();
            let entry = guard.jinja_entries.back().unwrap();
            assert_eq!(&entry.tokens[p1.len()..], &[id_a, id_b]);
        }

        // 4. "cancelled" -> keeps ALL generated tokens (even if last token isn't stripped).
        tok.clear_turn_token_history();
        let p1 = tok
            .apply_chat_template_with_config(&t1, true, &cfg, true)
            .unwrap();
        tok.record_turn_token_history(salt, &p1, &[id_a, id_b], "cancelled", im_end, &[], false);
        {
            let guard = tok.turn_history.lock().unwrap();
            let entry = guard.jinja_entries.back().unwrap();
            assert_eq!(&entry.tokens[p1.len()..], &[id_a, id_b]);
        }

        // 5. "stop" with ONLY EOS token -> generated_body is empty -> skips recording!
        tok.clear_turn_token_history();
        let p1 = tok
            .apply_chat_template_with_config(&t1, true, &cfg, true)
            .unwrap();
        tok.record_turn_token_history(salt, &p1, &[im_end], "stop", im_end, &[], false);
        {
            let guard = tok.turn_history.lock().unwrap();
            assert!(guard.jinja_entries.is_empty());
        }
    }

    #[test]
    fn jinja_replay_preserves_real_control_delimiters_over_ordinary_tokens() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        let im_end = tok.im_end_id().unwrap();
        let think_end = tok.inner().token_to_id("</think>").unwrap();
        let salt = crate::engine::params::cache_salt(Some("tenant-delim"));
        let cfg = ChatConfig {
            cache_salt: Some("tenant-delim".to_string()),
            ..Default::default()
        };

        // Helper: encode `text` strictly into ordinary single-byte tokens (never added tokens).
        let ordinary_bytes = |s: &str| -> Vec<u32> {
            s.as_bytes()
                .iter()
                .map(|&b| {
                    let sym = byte_level_str(&String::from_utf8(vec![b]).unwrap());
                    tok.inner().token_to_id(&sym).unwrap()
                })
                .collect()
        };

        // 1. Closing delimiter `<|im_end|>` covered entirely inside copied prefix:
        //    Turn 1 emits split `[a, b]` followed by ORDINARY byte tokens spelling
        //    `<|im_end|>` (not `im_end`!). On Turn 2, the template emits a real
        //    `<|im_end|>\n` right after `"ab"`. Guard 2 MUST back off before
        //    `<|im_end|>` so `[a, b]` is preserved AND `<|im_end|>` is the real
        //    control token ID!
        let p1 = tok
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        let mut gen1 = vec![id_a, id_b];
        gen1.extend(ordinary_bytes("<|im_end|>"));
        tok.record_turn_token_history(salt, &p1, &gen1, "length", im_end, &[], false);

        let t2 = vec![
            msg("user", "Hi"),
            msg("assistant", "ab"),
            msg("user", "Next"),
        ];
        let p2 = tok
            .apply_chat_template_with_config(&t2, true, &cfg, true)
            .unwrap();
        let p2_baseline = tok
            .apply_chat_template_with_config(&t2, true, &cfg, false)
            .unwrap();

        assert_eq!(
            &p2[p1.len()..p1.len() + 2],
            &[id_a, id_b],
            "split [a, b] before the closing delimiter must still be preserved"
        );
        assert_eq!(
            p2[p1.len() + 2],
            im_end,
            "template's real <|im_end|> delimiter must NOT be replaced with ordinary tokens"
        );
        assert_eq!(
            p2.iter().filter(|&&id| id == im_end).count(),
            p2_baseline.iter().filter(|&&id| id == im_end).count(),
            "exact same number of real <|im_end|> control tokens as canonical encoding"
        );
        assert_eq!(
            tok.decode_sync(&p2, false).unwrap(),
            tok.decode_sync(&p2_baseline, false).unwrap()
        );

        // 2. Added `</think>` delimiter emitted as ordinary bytes mid-reply:
        //    Turn 1 emits `<think>\nab` (split `[a, b]`) + ordinary bytes `</think>\n\nab`.
        //    Turn 2 renders with real `</think>` added token.
        tok.clear_turn_token_history();
        let p1_think = tok
            .apply_chat_template_with_config(&[msg("user", "Think")], true, &cfg, true)
            .unwrap();
        let mut gen_think = Vec::new();
        gen_think.extend(tok.encode_sync("<think>\n", Some(false)).unwrap());
        gen_think.push(id_a);
        gen_think.push(id_b);
        gen_think.extend(ordinary_bytes("\n</think>\n\nab"));
        tok.record_turn_token_history(salt, &p1_think, &gen_think, "length", im_end, &[], false);

        let mut asst_think = msg("assistant", "ab");
        asst_think.reasoning_content = Some("ab".to_string());
        let t2_think = vec![msg("user", "Think"), asst_think, msg("user", "More")];
        let p2_think = tok
            .apply_chat_template_with_config(&t2_think, true, &cfg, true)
            .unwrap();
        // Baseline on a different (empty) salt with `preserve_thinking = true` so
        // the template still renders `<think>...</think>` canonically.
        let cfg_clean = ChatConfig {
            cache_salt: Some("tenant-delim-clean-baseline".to_string()),
            ..Default::default()
        };
        let p2_think_base = tok
            .apply_chat_template_with_config(&t2_think, true, &cfg_clean, true)
            .unwrap();
        assert_eq!(
            p2_think.iter().filter(|&&id| id == think_end).count(),
            1,
            "spliced Turn 2 must emit the real </think> added token"
        );
        assert_eq!(
            p2_think.iter().filter(|&&id| id == think_end).count(),
            p2_think_base.iter().filter(|&&id| id == think_end).count(),
            "real </think> added token must never be replaced by ordinary byte tokens"
        );
        // Split [a, b] inside the thinking prefix BEFORE `</think>` is still rescued!
        let think_open_len = tok.encode_sync("<think>\n", Some(false)).unwrap().len();
        assert_eq!(
            &p2_think[p1_think.len() + think_open_len..p1_think.len() + think_open_len + 2],
            &[id_a, id_b]
        );

        // 3. Exact full-text match where recorded entry had ordinary `<|im_end|>` bytes:
        //    Guard 2 must run BEFORE the exact-match early return so ordinary bytes
        //    never replace the canonical `<|im_end|>` token.
        tok.clear_turn_token_history();
        let (p_exact_1, _) = tok
            .encode_prompt_with_history("<|im_start|>user\nhi<|im_end|>", Some(salt))
            .unwrap();
        let mut gen_exact = vec![id_a, id_b];
        gen_exact.extend(ordinary_bytes("<|im_end|>"));
        tok.record_turn_token_history(salt, &p_exact_1, &gen_exact, "length", im_end, &[], false);
        let exact_query = "<|im_start|>user\nhi<|im_end|>ab<|im_end|>";
        let (p_exact_2, _) = tok
            .encode_prompt_with_history(exact_query, Some(salt))
            .unwrap();
        assert_eq!(
            p_exact_2.last().copied(),
            Some(im_end),
            "exact-length match must still emit real <|im_end|> control token"
        );
        assert_eq!(
            &p_exact_2[p_exact_1.len()..p_exact_1.len() + 2],
            &[id_a, id_b]
        );
    }

    #[test]
    fn active_prompt_pin_survives_concurrent_pending_eviction_and_releases_on_drop() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let im_end = tok.im_end_id().unwrap();
        let salt_slow = crate::engine::params::cache_salt(Some("slow-tenant"));
        let cfg_slow = ChatConfig {
            cache_salt: Some("slow-tenant".to_string()),
            ..Default::default()
        };

        // Slow Turn 1 renders and pins its prompt at admission.
        let slow_t1 = vec![msg("user", "Slow turn prompt")];
        let p1 = tok
            .apply_chat_template_with_config(&slow_t1, true, &cfg_slow, true)
            .unwrap();
        let pin = tok
            .pin_pending_prompt(salt_slow, &p1)
            .expect("rendered prompt must pin cleanly");
        {
            let guard = tok.turn_history.lock().unwrap();
            assert_eq!(guard.active_prompts.len(), 1);
            assert!(guard.active_bytes > 0);
        }

        // 100 distinct concurrent renders across other salts completely flush
        // `pending_prompts` (> MAX_PENDING_PROMPTS = 64).
        for i in 0..100usize {
            let other_cfg = ChatConfig {
                cache_salt: Some(format!("burst-tenant-{i}")),
                ..Default::default()
            };
            let _ = tok
                .apply_chat_template_with_config(
                    &[msg("user", &format!("Burst request #{i} payload"))],
                    true,
                    &other_cfg,
                    true,
                )
                .unwrap();
        }
        {
            let guard = tok.turn_history.lock().unwrap();
            assert!(
                guard.pending_prompts.len() <= MAX_PENDING_PROMPTS,
                "pending_prompts must remain bounded"
            );
            assert_eq!(
                guard.active_prompts.len(),
                1,
                "active pin must survive concurrent pending eviction"
            );
        }

        // Slow Turn 1 finally finishes while its pin is still live.
        tok.record_turn_token_history_with_pin(
            salt_slow,
            &p1,
            &[id_bu, id_ke, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Pinned(&pin),
        );
        drop(pin);
        {
            let guard = tok.turn_history.lock().unwrap();
            assert!(
                guard.active_prompts.is_empty(),
                "dropping PendingPromptPin must release active slot"
            );
            assert_eq!(
                guard.active_bytes, 0,
                "active_bytes must return to 0 on drop"
            );
        }

        // Slow Turn 2 must preserve split [id_bu, id_ke] from Slow Turn 1!
        let slow_t2 = vec![
            msg("user", "Slow turn prompt"),
            msg("assistant", "不可"),
            msg("user", "Next"),
        ];
        let p2 = tok
            .apply_chat_template_with_config(&slow_t2, true, &cfg_slow, true)
            .unwrap();
        assert_eq!(
            &p2[p1.len()..p1.len() + 2],
            &[id_bu, id_ke],
            "slow turn recorded via active pin must preserve split BPE tokens on Turn 2"
        );

        // Cancelled turn: pin acquired and dropped without completing leaks zero bytes.
        let cancel_pin = tok
            .pin_pending_prompt(salt_slow, &p2)
            .expect("second prompt must pin");
        drop(cancel_pin);
        {
            let guard = tok.turn_history.lock().unwrap();
            assert!(guard.active_prompts.is_empty());
            assert_eq!(guard.active_bytes, 0);
        }

        // Unpinned fallback: even if `pending_prompts` was flushed without holding
        // a pin, `record_turn_token_history` reconstructs prompt metadata from
        // `logical_prompt_tokens` and still records the turn!
        tok.clear_turn_token_history();
        let fallback_t1 = vec![msg("user", "Fallback turn prompt")];
        let p_fb1 = tok
            .apply_chat_template_with_config(&fallback_t1, true, &cfg_slow, true)
            .unwrap();
        for i in 0..80usize {
            let other_cfg = ChatConfig {
                cache_salt: Some(format!("flush-{i}")),
                ..Default::default()
            };
            let _ = tok
                .apply_chat_template_with_config(
                    &[msg("user", &format!("Flush #{i}"))],
                    true,
                    &other_cfg,
                    true,
                )
                .unwrap();
        }
        tok.record_turn_token_history(
            salt_slow,
            &p_fb1,
            &[id_bu, id_ke, im_end],
            "stop",
            im_end,
            &[],
            false,
        );
        let fallback_t2 = vec![
            msg("user", "Fallback turn prompt"),
            msg("assistant", "不可"),
            msg("user", "Again"),
        ];
        let p_fb2 = tok
            .apply_chat_template_with_config(&fallback_t2, true, &cfg_slow, true)
            .unwrap();
        assert_eq!(
            &p_fb2[p_fb1.len()..p_fb1.len() + 2],
            &[id_bu, id_ke],
            "unpinned fallback reconstruction must still record completed turn"
        );
    }

    #[test]
    fn concurrent_same_salt_nfc_and_nfd_renders_keep_distinct_pins() {
        use tokenizers::normalizers::unicode::NFC;

        // Build a ByteLevel BPE tokenizer with NFC normalization (matching
        // Qwen3.5/3.6/3.8 checkpoints) so NFC `"Café"` and NFD `"Cafe\u{0301}"`
        // encode to identical token IDs while having different raw UTF-8 bytes.
        let mut tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
        let mut raw = (*tok.inner()).clone();
        raw.with_normalizer(Some(NFC)).unwrap();
        tok =
            Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap();

        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_x = tok.inner().token_to_id(&byte_level_str("x")).unwrap();
        let im_end = tok.im_end_id().unwrap();
        let salt = crate::engine::params::cache_salt(Some("shared-tenant"));
        let cfg = ChatConfig {
            cache_salt: Some("shared-tenant".to_string()),
            ..Default::default()
        };

        let nfc_prompt = "Caf\u{00E9}"; // composed (5 bytes)
        let nfd_prompt = "Cafe\u{0301}"; // decomposed (6 bytes)
        assert_ne!(nfc_prompt.as_bytes(), nfd_prompt.as_bytes());

        // Owner A renders NFC prompt and pins it while in-flight.
        let p_nfc = tok
            .apply_chat_template_with_config(&[msg("user", nfc_prompt)], true, &cfg, true)
            .unwrap();
        let pin_nfc = tok
            .pin_pending_prompt(salt, &p_nfc)
            .expect("NFC render must pin");

        // Concurrently (before Owner A completes!), Owner B renders NFD prompt
        // on the SAME cache_salt. NFC normalization yields identical token IDs!
        let p_nfd = tok
            .apply_chat_template_with_config(&[msg("user", nfd_prompt)], true, &cfg, true)
            .unwrap();
        assert_eq!(
            p_nfc, p_nfd,
            "NFC and NFD prompts must produce identical token IDs under NFC normalizer"
        );
        let pin_nfd = tok
            .pin_pending_prompt(salt, &p_nfd)
            .expect("NFD render must get its own distinct pin");

        {
            let guard = tok.turn_history.lock().unwrap();
            assert_eq!(
                guard.active_prompts.len(),
                2,
                "concurrent NFC and NFD renders must NOT clobber each other's active pin"
            );
        }

        // Owner B finishes first with `[不, 可]`; Owner A finishes second with `[不, 可, x]`.
        tok.record_turn_token_history_with_pin(
            salt,
            &p_nfd,
            &[id_bu, id_ke, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Pinned(&pin_nfd),
        );
        drop(pin_nfd);

        tok.record_turn_token_history_with_pin(
            salt,
            &p_nfc,
            &[id_bu, id_ke, id_x, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Pinned(&pin_nfc),
        );
        drop(pin_nfc);

        {
            let guard = tok.turn_history.lock().unwrap();
            assert!(guard.active_prompts.is_empty());
            assert_eq!(guard.active_bytes, 0);
        }

        // Owner B resends its original NFD spelling on Turn 2 -> preserves `[id_bu, id_ke]`!
        let p2_nfd = tok
            .apply_chat_template_with_config(
                &[
                    msg("user", nfd_prompt),
                    msg("assistant", "不可"),
                    msg("user", "more"),
                ],
                true,
                &cfg,
                true,
            )
            .unwrap();
        assert_eq!(
            &p2_nfd[p_nfd.len()..p_nfd.len() + 2],
            &[id_bu, id_ke],
            "Owner B's NFD Turn 2 must match its own recorded NFD entry"
        );

        // Owner A resends its original NFC spelling on Turn 2 -> preserves `[id_bu, id_ke, id_x]`!
        let p2_nfc = tok
            .apply_chat_template_with_config(
                &[
                    msg("user", nfc_prompt),
                    msg("assistant", "不可x"),
                    msg("user", "more"),
                ],
                true,
                &cfg,
                true,
            )
            .unwrap();
        assert_eq!(
            &p2_nfc[p_nfc.len()..p_nfc.len() + 3],
            &[id_bu, id_ke, id_x],
            "Owner A's NFC Turn 2 must match its own recorded NFC entry"
        );

        // Live continuation isolation (Round 3 Finding 1):
        // Peer A (NFC) pins Turn 2 (`p2_nfc_split`, containing `[id_bu, id_ke]`).
        // Concurrently, Peer B (NFD) renders `full_tokens` with merged `id_buke`
        // (different from `p2_nfc_split`), then runs `register_and_pin_continuation_prompt`
        // whose `continuation_comparison_tokens` happens to equal `p2_nfc_split`!
        // Peer B MUST get its OWN NFD pin (never borrowing Peer A's NFC pin).
        let peer_a_t2_msgs = vec![
            msg("user", nfc_prompt),
            msg("assistant", "不可"),
            msg("user", "more"),
        ];
        // Note: Turn 1 for Owner A had `"不可x"`, while Owner B had `"不可"`.
        // Record a fresh NFC Turn 1 `"不可"` too so BOTH NFC and NFD entries exist
        // for `cached_split = p_nfc ++ [id_bu, id_ke]`.
        let p_nfc_fresh = tok
            .apply_chat_template_with_config(&[msg("user", nfc_prompt)], true, &cfg, true)
            .unwrap();
        let pin_nfc_fresh = tok.pin_pending_prompt(salt, &p_nfc_fresh).unwrap();
        tok.record_turn_token_history_with_pin(
            salt,
            &p_nfc_fresh,
            &[id_bu, id_ke, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Pinned(&pin_nfc_fresh),
        );
        drop(pin_nfc_fresh);

        // Peer A renders Turn 2 (NFC) -> gets `p2_split`, pins it while in-flight.
        let p2_peer_a = tok
            .apply_chat_template_with_config(&peer_a_t2_msgs, true, &cfg, true)
            .unwrap();
        assert_eq!(&p2_peer_a[p_nfc.len()..p_nfc.len() + 2], &[id_bu, id_ke]);
        let pin_peer_a = tok
            .pin_pending_prompt(salt, &p2_peer_a)
            .expect("Peer A Turn 2 must pin");

        // Peer B (NFD) renders a fresh prompt whose `full_tokens` differ from
        // `p2_peer_a` (simulate `full_tokens` having merged `id_buke` by encoding
        // via a baseline render, then stashing NFD's raw render into pending_prompts).
        let peer_b_t2_msgs = vec![
            msg("user", nfd_prompt),
            msg("assistant", "不可"),
            msg("user", "more"),
        ];
        // Force a merged `full_tokens` for Peer B by rendering with a different text
        // or baseline, while its live continuation has `cached_split ++ suffix_tokens == p2_peer_a`.
        let mut cached_split = p_nfd.clone();
        cached_split.extend_from_slice(&[id_bu, id_ke]);
        let suffix_text = "<|im_end|><|im_start|>usermore<|im_end|><|im_start|>assistant";
        let suffix_tokens = tok.encode_sync(suffix_text, Some(false)).unwrap();
        let mut cont_tokens = cached_split.clone();
        cont_tokens.extend_from_slice(&suffix_tokens);
        assert_eq!(cont_tokens, p2_peer_a);

        // Render Peer B's NFD fresh prompt (we simulate a different `full_tokens`
        // length/hash so `cont_tokens != full_tokens`, e.g. from a fresh merged render).
        let full_tokens_merged = tok
            .apply_chat_template_with_config(&peer_b_t2_msgs, true, &cfg, false)
            .unwrap();
        assert_ne!(cont_tokens, full_tokens_merged);
        // Stash Peer B's NFD raw render under `full_tokens_merged` to mirror admission.
        let nfd_t2_text = tok.decode_sync(&p2_nfd, false).unwrap();
        let nfd_t2_raw = nfd_t2_text.replacen(nfc_prompt, nfd_prompt, 1);
        assert!(nfd_t2_raw.contains(nfd_prompt));
        let (full_offs_u32, full_clean) = offsets_and_clean_split_from_encode(
            &nfd_t2_raw,
            Qwen3Tokenizer::encode_internal(&tok.tokenizer, nfd_t2_raw.as_str(), Some(false))
                .unwrap()
                .get_offsets(),
            0,
        )
        .unwrap();
        tok.turn_history
            .lock()
            .unwrap()
            .stash_pending(PendingRenderedPrompt {
                prompt_hash: hash_tokens(&full_tokens_merged),
                cache_salt: salt,
                text_hash: hash_bytes(nfd_t2_raw.as_bytes()),
                text: nfd_t2_raw,
                prompt_ids_len: full_tokens_merged.len(),
                offsets: full_offs_u32,
                clean_split: full_clean,
                first_gen_byte: None,
                approx_bytes: 512,
                access_seq: 0,
            });

        let pin_peer_b_cont = tok
            .register_and_pin_continuation_prompt(
                salt,
                &full_tokens_merged,
                &cached_split,
                suffix_text,
                &suffix_tokens,
                &cont_tokens,
            )
            .expect("Peer B continuation must register its own NFD pin");

        {
            let guard = tok.turn_history.lock().unwrap();
            assert_eq!(
                guard.active_prompts.len(),
                2,
                "Peer B's NFD continuation must NOT borrow Peer A's active NFC pin"
            );
            assert_ne!(
                pin_peer_b_cont.key, pin_peer_a.key,
                "Peer B's NFD continuation pin must carry NFD text_hash, not Peer A's NFC text_hash"
            );
        }

        // Complete Peer B's continuation with `[id_bu, id_ke, id_x]` and verify
        // Peer B's next NFD SessionStart hits it!
        tok.record_turn_token_history_with_pin(
            salt,
            &cont_tokens,
            &[id_bu, id_ke, id_x, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Pinned(&pin_peer_b_cont),
        );
        drop(pin_peer_b_cont);
        drop(pin_peer_a);

        let peer_b_t3_msgs = vec![
            msg("user", nfd_prompt),
            msg("assistant", "不可"),
            msg("user", "more"),
            msg("assistant", "不可x"),
            msg("user", "next"),
        ];
        let p3_peer_b = tok
            .apply_chat_template_with_config(&peer_b_t3_msgs, true, &cfg, true)
            .unwrap();
        assert_eq!(
            &p3_peer_b[cont_tokens.len()..cont_tokens.len() + 3],
            &[id_bu, id_ke, id_x],
            "Peer B's NFD Turn 3 SessionStart must hit its continuation-recorded NFD entry"
        );
    }

    #[test]
    fn divergent_continuation_preserves_raw_suffix_unicode_spelling_for_nfc_and_nfd() {
        use tokenizers::normalizers::unicode::NFC;

        let mut tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
        let mut raw = (*tok.inner()).clone();
        raw.with_normalizer(Some(NFC)).unwrap();
        tok =
            Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap();

        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_x = tok.inner().token_to_id(&byte_level_str("x")).unwrap();
        let id_y = tok.inner().token_to_id(&byte_level_str("y")).unwrap();
        let im_end = tok.im_end_id().unwrap();
        let salt = crate::engine::params::cache_salt(Some("shared-tenant-suffix"));
        let cfg = ChatConfig {
            cache_salt: Some("shared-tenant-suffix".to_string()),
            ..Default::default()
        };

        let nfc_msg = "Caf\u{00E9}"; // 5 bytes
        let nfd_msg = "Cafe\u{0301}"; // 6 bytes
        assert_ne!(nfc_msg.as_bytes(), nfd_msg.as_bytes());

        // Turn 1: ASCII user prompt, assistant generates split `[id_bu, id_ke]`.
        let p1 = tok
            .apply_chat_template_with_config(&[msg("user", "start")], true, &cfg, true)
            .unwrap();
        let pin1 = tok.pin_pending_prompt(salt, &p1).unwrap();
        tok.record_turn_token_history_with_pin(
            salt,
            &p1,
            &[id_bu, id_ke, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Pinned(&pin1),
        );
        drop(pin1);

        let mut cached_split = p1.clone();
        cached_split.extend_from_slice(&[id_bu, id_ke]);

        // Decoded suffix (as produced by `render_live_continuation` from NFC decode):
        let decoded_suffix_nfc =
            format!("<|im_end|><|im_start|>user{nfc_msg}<|im_end|><|im_start|>assistant");
        let suffix_tokens = tok.encode_sync(&decoded_suffix_nfc, Some(false)).unwrap();
        let mut cont_tokens = cached_split.clone();
        cont_tokens.extend_from_slice(&suffix_tokens);

        // Helper to simulate `admit_paged_turn` when `full_tokens` has merged `id_buke`
        // (divergent from `cont_tokens`) while `pending_prompts` holds the raw render.
        let stash_merged_full = |user_t2: &str| -> Vec<u32> {
            let msgs = vec![
                msg("user", "start"),
                msg("assistant", "不可"),
                msg("user", user_t2),
            ];
            let full_merged = tok
                .apply_chat_template_with_config(&msgs, true, &cfg, false)
                .unwrap();
            assert_ne!(full_merged, cont_tokens);
            let raw_text = format!(
                "<|im_start|>userstart<|im_end|><|im_start|>assistant不可<|im_end|><|im_start|>user{user_t2}<|im_end|><|im_start|>assistant"
            );
            let enc =
                Qwen3Tokenizer::encode_internal(&tok.tokenizer, raw_text.as_str(), Some(false))
                    .unwrap();
            assert_eq!(enc.get_ids(), full_merged.as_slice());
            let (offs_u32, clean) =
                offsets_and_clean_split_from_encode(&raw_text, enc.get_offsets(), 0).unwrap();
            tok.turn_history
                .lock()
                .unwrap()
                .stash_pending(PendingRenderedPrompt {
                    prompt_hash: hash_tokens(&full_merged),
                    cache_salt: salt,
                    text_hash: hash_bytes(raw_text.as_bytes()),
                    text: raw_text,
                    prompt_ids_len: full_merged.len(),
                    offsets: offs_u32,
                    clean_split: clean,
                    first_gen_byte: None,
                    approx_bytes: 512,
                    access_seq: 0,
                });
            full_merged
        };

        // Peer A (NFC in new user message) and Peer B (NFD in new user message)
        // both run divergent live continuations concurrently on the same salt.
        let full_a = stash_merged_full(nfc_msg);
        let pin_a = tok
            .register_and_pin_continuation_prompt(
                salt,
                &full_a,
                &cached_split,
                &decoded_suffix_nfc,
                &suffix_tokens,
                &cont_tokens,
            )
            .expect("NFC divergent continuation must pin");

        let full_b = stash_merged_full(nfd_msg);
        assert_eq!(full_a, full_b);
        let pin_b = tok
            .register_and_pin_continuation_prompt(
                salt,
                &full_b,
                &cached_split,
                &decoded_suffix_nfc,
                &suffix_tokens,
                &cont_tokens,
            )
            .expect("NFD divergent continuation must pin");

        assert_ne!(
            pin_a.key, pin_b.key,
            "NFC and NFD newly appended user messages must produce distinct pin keys"
        );
        {
            let guard = tok.turn_history.lock().unwrap();
            assert_eq!(guard.active_prompts.len(), 2);
        }

        // Complete Peer A with `[id_bu, id_ke, id_x]` and Peer B with `[id_bu, id_ke, id_y]`.
        tok.record_turn_token_history_with_pin(
            salt,
            &cont_tokens,
            &[id_bu, id_ke, id_x, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Pinned(&pin_a),
        );
        drop(pin_a);

        tok.record_turn_token_history_with_pin(
            salt,
            &cont_tokens,
            &[id_bu, id_ke, id_y, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Pinned(&pin_b),
        );
        drop(pin_b);

        // Both follow-up SessionStarts preserve their split reply tokens!
        let t3_nfc = tok
            .apply_chat_template_with_config(
                &[
                    msg("user", "start"),
                    msg("assistant", "不可"),
                    msg("user", nfc_msg),
                    msg("assistant", "不可x"),
                    msg("user", "next"),
                ],
                true,
                &cfg,
                true,
            )
            .unwrap();
        assert_eq!(
            &t3_nfc[cont_tokens.len()..cont_tokens.len() + 3],
            &[id_bu, id_ke, id_x],
            "NFC Turn 3 SessionStart must preserve Peer A's split reply tokens"
        );

        let t3_nfd = tok
            .apply_chat_template_with_config(
                &[
                    msg("user", "start"),
                    msg("assistant", "不可"),
                    msg("user", nfd_msg),
                    msg("assistant", "不可y"),
                    msg("user", "next"),
                ],
                true,
                &cfg,
                true,
            )
            .unwrap();
        assert_eq!(
            &t3_nfd[cont_tokens.len()..cont_tokens.len() + 3],
            &[id_bu, id_ke, id_y],
            "NFD Turn 3 SessionStart must preserve Peer B's split reply tokens"
        );
    }

    #[test]
    fn pin_refusal_under_budget_cap_never_borrows_active_peer_prompt() {
        use tokenizers::normalizers::unicode::NFC;

        let mut tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
        let mut raw = (*tok.inner()).clone();
        raw.with_normalizer(Some(NFC)).unwrap();
        tok =
            Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap();

        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_x = tok.inner().token_to_id(&byte_level_str("x")).unwrap();
        let im_end = tok.im_end_id().unwrap();
        let salt = crate::engine::params::cache_salt(Some("budget-cap-tenant"));
        let cfg = ChatConfig {
            cache_salt: Some("budget-cap-tenant".to_string()),
            ..Default::default()
        };

        let nfc_prompt = "Caf\u{00E9}";
        let nfd_prompt = "Cafe\u{0301}";

        // Peer A renders NFC prompt and pins it cleanly.
        let p_nfc = tok
            .apply_chat_template_with_config(&[msg("user", nfc_prompt)], true, &cfg, true)
            .unwrap();
        let pin_a = tok
            .pin_pending_prompt(salt, &p_nfc)
            .expect("Peer A NFC prompt must pin");

        // Saturate active_bytes to MAX_ACTIVE_PINNED_BYTES so the next distinct pin is refused.
        let filler_bytes = {
            let mut guard = tok.turn_history.lock().unwrap();
            let slack = MAX_ACTIVE_PINNED_BYTES - guard.active_bytes;
            guard.active_bytes += slack;
            slack
        };

        // Peer B renders NFD prompt on the SAME salt -> identical token IDs, pin refused!
        let p_nfd = tok
            .apply_chat_template_with_config(&[msg("user", nfd_prompt)], true, &cfg, true)
            .unwrap();
        assert_eq!(p_nfc, p_nfd);
        let pin_b = tok.pin_pending_prompt(salt, &p_nfd);
        assert!(
            pin_b.is_none(),
            "NFD pin must be refused when active_bytes is at cap"
        );
        {
            let guard = tok.turn_history.lock().unwrap();
            assert!(
                guard.pending_prompts.is_empty(),
                "refused pin entry must be dropped from pending_prompts"
            );
            assert_eq!(guard.active_prompts.len(), 1);
        }

        // Peer B completes with TurnHistoryPin::Refused, inside PendingPinScope::enter(None),
        // AND via bare record_turn_token_history while Peer A is still active:
        // NONE of them may borrow Peer A's active NFC prompt or record Peer B's reply!
        tok.record_turn_token_history_with_pin(
            salt,
            &p_nfd,
            &[id_bu, id_ke, id_x, im_end],
            "stop",
            im_end,
            &[],
            false,
            TurnHistoryPin::Refused,
        );
        {
            let _scope = PendingPinScope::enter(&tok, None);
            tok.record_turn_token_history(
                salt,
                &p_nfd,
                &[id_bu, id_ke, id_x, im_end],
                "stop",
                im_end,
                &[],
                false,
            );
        }
        tok.record_turn_token_history(
            salt,
            &p_nfd,
            &[id_bu, id_ke, id_x, im_end],
            "stop",
            im_end,
            &[],
            false,
        );
        {
            let guard = tok.turn_history.lock().unwrap();
            assert!(
                guard.jinja_entries.is_empty(),
                "refused NFD turn must NEVER record under active Peer A's NFC prompt"
            );
        }

        // Restore synthetic filler bytes, then complete Peer A through PendingPinScope
        // (WholeTurn path) and verify Peer A's NFC Turn 2 preserves `[id_bu, id_ke]`.
        {
            let mut guard = tok.turn_history.lock().unwrap();
            guard.active_bytes -= filler_bytes;
        }
        {
            let _scope = PendingPinScope::enter(&tok, Some(&pin_a));
            tok.record_turn_token_history(
                salt,
                &p_nfc,
                &[id_bu, id_ke, im_end],
                "stop",
                im_end,
                &[],
                false,
            );
        }
        drop(pin_a);

        let p2_nfc = tok
            .apply_chat_template_with_config(
                &[
                    msg("user", nfc_prompt),
                    msg("assistant", "不可"),
                    msg("user", "next"),
                ],
                true,
                &cfg,
                true,
            )
            .unwrap();
        assert_eq!(
            &p2_nfc[p_nfc.len()..p_nfc.len() + 2],
            &[id_bu, id_ke],
            "Peer A's NFC Turn 2 must preserve its own split reply via PendingPinScope"
        );
    }

    #[test]
    fn normalizer_seam_parity_for_jinja_and_inkling2() {
        use tokenizers::normalizers::unicode::NFC;
        use tokenizers::normalizers::{Prepend, Replace, Strip};

        let make_with_norm = |norm: tokenizers::NormalizerWrapper| -> Qwen3Tokenizer {
            let base = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
            let mut raw = (*base.inner()).clone();
            raw.with_normalizer(Some(norm)).unwrap();
            Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap()
        };

        let salt = crate::engine::params::cache_salt(Some("norm-seam-tenant"));
        let cfg = ChatConfig {
            cache_salt: Some("norm-seam-tenant".to_string()),
            ..Default::default()
        };

        // Helper verifying warm-vs-cold decoded text parity (and optional split-token check)
        // on BOTH Jinja and Inkling2 for a given normalizer, Turn 1 reply tokens, and Turn 2 edited reply.
        let check_both = |label: &str,
                          tok: &Qwen3Tokenizer,
                          reply1_tokens: &[u32],
                          reply2_text: &str,
                          expect_split_prefix: Option<&[u32]>| {
            let im_end = tok.im_end_id().unwrap();

            // --- Jinja ---
            let p1 = tok
                .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
                .unwrap();
            let mut gen1 = reply1_tokens.to_vec();
            gen1.push(im_end);
            tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

            let t2 = vec![
                msg("user", "Hi"),
                msg("assistant", reply2_text),
                msg("user", "ok"),
            ];
            let warm = tok
                .apply_chat_template_with_config(&t2, true, &cfg, true)
                .unwrap();
            let cold = tok
                .apply_chat_template_with_config(&t2, true, &cfg, false)
                .unwrap();
            assert_eq!(
                tok.decode_sync(&warm, false).unwrap(),
                tok.decode_sync(&cold, false).unwrap(),
                "Jinja warm vs cold decoded mismatch for {label}"
            );
            if let Some(expected_prefix) = expect_split_prefix {
                assert_eq!(
                    &warm[p1.len()..p1.len() + expected_prefix.len()],
                    expected_prefix,
                    "Jinja must preserve expected split prefix for {label}"
                );
            }

            // --- Inkling2 ---
            let prefix_ids = vec![im_end]; // synthetic wire prefix
            tok.record_turn_token_history(salt, &prefix_ids, &gen1, "stop", im_end, &[], true);
            let ink_cold = encode_literal_text_encoding(tok.inner(), reply2_text)
                .unwrap()
                .get_ids()
                .to_vec();
            let ink_warm = match tok
                .match_inkling2_assistant_block(salt, &prefix_ids, reply2_text, false)
                .unwrap()
            {
                Some((ids, _)) => ids,
                None => ink_cold.clone(),
            };
            assert_eq!(
                tok.decode_sync(&ink_warm, false).unwrap(),
                tok.decode_sync(&ink_cold, false).unwrap(),
                "Inkling2 warm vs cold decoded mismatch for {label}"
            );
            if let Some(expected_prefix) = expect_split_prefix {
                assert_eq!(
                    &ink_warm[..expected_prefix.len()],
                    expected_prefix,
                    "Inkling2 must preserve expected split prefix for {label}"
                );
            }
        };

        // 1. NFC Hangul Jamo composition (`U+1100` + `U+1161` -> `U+AC00`) on BOTH renderers.
        {
            let tok = make_with_norm(NFC.into());
            let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
            let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
            let mut r1 = vec![id_a, id_b];
            r1.extend(tok.encode_sync("\u{1100}", Some(false)).unwrap());
            check_both(
                "NFC Hangul Jamo",
                &tok,
                &r1,
                "ab\u{1100}\u{1161}",
                Some(&[id_a, id_b]),
            );
        }

        // 2. Strip(left=true) at interior space (`"ab"` -> `"ab cd"`): standalone encode
        //    of `" cd"` would drop the space; guard must preserve `"ab cd"` on BOTH renderers.
        {
            let tok = make_with_norm(Strip::new(true, false).into());
            let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
            let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
            check_both("Strip interior space", &tok, &[id_a, id_b], "ab cd", None);
        }

        // 3. Prepend("▁"):
        //    - Mid-segment edit (`"ab"` -> `"abcd"`): must NOT inject spurious `▁` on BOTH renderers.
        //    - Turn-end Jinja seam (`"ab"` before added `<|im_end|>`): MUST preserve split `[a, b]`!
        {
            let tok = make_with_norm(Prepend::new("\u{2581}".to_string()).into());
            let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
            let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
            check_both("Prepend partial suffix", &tok, &[id_a, id_b], "abcd", None);

            // Jinja turn-end seam right before `<|im_end|>`: must still splice and keep `[id_a, id_b]`.
            let im_end = tok.im_end_id().unwrap();
            let p1 = tok
                .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
                .unwrap();
            tok.record_turn_token_history(
                salt,
                &p1,
                &[id_a, id_b, im_end],
                "stop",
                im_end,
                &[],
                false,
            );
            let p2 = tok
                .apply_chat_template_with_config(
                    &[msg("user", "Hi"), msg("assistant", "ab"), msg("user", "ok")],
                    true,
                    &cfg,
                    true,
                )
                .unwrap();
            assert_eq!(
                &p2[p1.len()..p1.len() + 2],
                &[id_a, id_b],
                "Prepend normalizer at Jinja added-token turn-end seam must still preserve split [a, b]"
            );
        }

        // 4a. Replace("00", "X"): `"ab0"` extended to `"ab00"` MUST rewrite to `"abX"` on BOTH renderers.
        {
            let tok = make_with_norm(Replace::new("00", "X").unwrap().into());
            let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
            let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
            let id_0 = tok.inner().token_to_id(&byte_level_str("0")).unwrap();
            check_both(
                "Replace(00->X)",
                &tok,
                &[id_a, id_b, id_0],
                "ab00",
                Some(&[id_a, id_b]),
            );
        }

        // 4b. Replace("0c", "X"): `"ab"` extended to `"abcd"` has NO `"0c"` in the real text,
        //     so BOTH renderers MUST preserve split `[a, b]` (no synthetic-sentinel false positive!).
        {
            let tok = make_with_norm(Replace::new("0c", "X").unwrap().into());
            let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
            let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
            check_both(
                "Replace(0c->X) no false positive",
                &tok,
                &[id_a, id_b],
                "abcd",
                Some(&[id_a, id_b]),
            );
        }

        // 5. Normalized added token (`normalized: true`) with left `Strip`:
        //    In `tokenizers` 0.23.2, normalized added tokens do NOT split the input
        //    before normalization. Extending `ab<mark>` to `ab<mark> cd` must NOT
        //    encode `" cd"` alone and drop its interior space.
        {
            let base = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
            let mut raw = (*base.inner()).clone();
            raw.with_normalizer(Some(Strip::new(true, false))).unwrap();
            raw.add_tokens([AddedToken::from("<mark>", false).normalized(true)])
                .unwrap();
            let tok = Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string()))
                .unwrap();
            let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
            let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
            let id_mark = tok.inner().token_to_id("<mark>").unwrap();
            let im_end = tok.im_end_id().unwrap();

            let p1 = tok
                .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
                .unwrap();
            tok.record_turn_token_history(
                salt,
                &p1,
                &[id_a, id_b, id_mark, im_end],
                "stop",
                im_end,
                &[],
                false,
            );
            let t2 = vec![
                msg("user", "Hi"),
                msg("assistant", "ab<mark> cd"),
                msg("user", "ok"),
            ];
            let warm = tok
                .apply_chat_template_with_config(&t2, true, &cfg, true)
                .unwrap();
            let cold = tok
                .apply_chat_template_with_config(&t2, true, &cfg, false)
                .unwrap();
            assert_eq!(
                tok.decode_sync(&warm, false).unwrap(),
                tok.decode_sync(&cold, false).unwrap(),
                "normalized added token edge under left Strip must preserve interior space"
            );
            assert!(
                tok.decode_sync(&warm, false)
                    .unwrap()
                    .contains("ab<mark> cd"),
                "decoded warm prompt must retain the space after <mark>"
            );
        }

        // 6. Right `Strip` at the Turn 1 prompt-to-generation join:
        //    When Turn 1's generation prompt ends in `assistant\n`, right Strip drops
        //    the trailing `\n` on Turn 1 cold encode, whereas Turn 2 cold encode keeps
        //    `\n` as interior text in `assistant\nab`. Recording must reject the altered
        //    prompt-to-generation join so Turn 2 keeps `\n`.
        {
            const NL_CHATML_TEMPLATE: &str = "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
            let base = build_drift_bpe_tokenizer(NL_CHATML_TEMPLATE, &[("a", "b")]);
            let mut raw = (*base.inner()).clone();
            raw.with_normalizer(Some(Strip::new(false, true))).unwrap();
            let tok =
                Qwen3Tokenizer::from_tokenizer(raw, Some(NL_CHATML_TEMPLATE.to_string())).unwrap();
            let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
            let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
            let im_end = tok.im_end_id().unwrap();

            let p1 = tok
                .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
                .unwrap();
            tok.record_turn_token_history(
                salt,
                &p1,
                &[id_a, id_b, im_end],
                "stop",
                im_end,
                &[],
                false,
            );
            let t2 = vec![msg("user", "Hi"), msg("assistant", "ab"), msg("user", "ok")];
            let warm = tok
                .apply_chat_template_with_config(&t2, true, &cfg, true)
                .unwrap();
            let cold = tok
                .apply_chat_template_with_config(&t2, true, &cfg, false)
                .unwrap();
            assert_eq!(
                tok.decode_sync(&warm, false).unwrap(),
                tok.decode_sync(&cold, false).unwrap(),
                "right Strip at prompt-to-generation join must not drop Turn 1 trailing newline"
            );
            assert!(
                tok.decode_sync(&warm, false)
                    .unwrap()
                    .contains("assistant\nab"),
                "decoded warm prompt must preserve the newline between assistant and ab"
            );
        }

        // 7. Configured tokenizer truncation limit:
        //    Each piece fits individually within `max_length`, but their sum exceeds it.
        //    Warm replay must fail open to cold encoding so it never exceeds `max_length`.
        {
            let base = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
            let mut raw = (*base.inner()).clone();
            let limit = 48usize;
            raw.with_truncation(Some(tokenizers::TruncationParams {
                max_length: limit,
                ..Default::default()
            }))
            .unwrap();
            let tok = Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string()))
                .unwrap();
            let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
            let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
            let im_end = tok.im_end_id().unwrap();

            let p1 = tok
                .apply_chat_template_with_config(&[msg("user", "Hello world")], true, &cfg, true)
                .unwrap();
            assert!(p1.len() < limit);
            let reply1 = vec![id_a, id_b, id_a, id_b, id_a, id_b, im_end];
            assert!(p1.len() + reply1.len() <= limit);
            tok.record_turn_token_history(salt, &p1, &reply1, "stop", im_end, &[], false);

            let t2 = vec![
                msg("user", "Hello world"),
                msg("assistant", "ababab"),
                msg(
                    "user",
                    "follow-up message pushing combined tokens past limit",
                ),
            ];
            let warm = tok
                .apply_chat_template_with_config(&t2, true, &cfg, true)
                .unwrap();
            let cold = tok
                .apply_chat_template_with_config(&t2, true, &cfg, false)
                .unwrap();
            assert_eq!(warm.len(), limit, "cold and warm must respect max_length");
            assert_eq!(
                warm, cold,
                "configured truncation must fail open to exact cold encoding"
            );
        }
    }

    /// Finding 1: Adopting persistent SSD anchors into a brand-new tokenizer
    /// (`seed_adopted_turn_tokens`) recovers split BPE tokenizations on Turn 2+
    /// across cold restarts — lazily (zero full decode at startup), with
    /// aligned prefix breakpoints, strict `cache_salt` isolation, short-prompt
    /// support, Inkling2 support, and clean purge on `clear_turn_token_history`.
    #[test]
    fn seeded_adopted_ssd_tokens_recover_split_bpe_lazily_with_salt_isolation_and_clear() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), (".", "\n\n")]);
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
        let id_dot = tok.inner().token_to_id(&byte_level_str(".")).unwrap();
        let id_nl2 = tok.inner().token_to_id(&byte_level_str("\n\n")).unwrap();
        let id_dot_nl2 = tok.inner().token_to_id(&byte_level_str(".\n\n")).unwrap();

        let sys_content = "S".repeat(2200);
        assert!(sys_content.len() >= HEADER_HASH_BYTES);

        let salt_a = 0xA001u64;
        let salt_b = 0xB002u64;
        let follow_prefix = "P".repeat(2200);
        let follow_full = format!("{follow_prefix}question.");
        let hint = PrefixBreakpointHint {
            message_index: 3,
            byte_offset: follow_prefix.len() as u32,
            priority: Some(true),
        };
        let cfg_a = ChatConfig {
            cache_salt: Some("salt-a".to_string()),
            prefix_breakpoint_hints: Some(vec![hint.clone()]),
            ..Default::default()
        };
        let cfg_b = ChatConfig {
            cache_salt: Some("salt-b".to_string()),
            prefix_breakpoint_hints: Some(vec![hint]),
            ..Default::default()
        };
        // Resolve the exact u64 salts `apply_chat_template_with_breakpoints` derives.
        let derived_salt_a = crate::engine::params::cache_salt(cfg_a.cache_salt.as_deref());
        let derived_salt_b = crate::engine::params::cache_salt(cfg_b.cache_salt.as_deref());
        assert_ne!(derived_salt_a, derived_salt_b);

        // Simulate Turn 1 prompt + generated split BPE tokens saved on SSD:
        // prompt1 ++ [id_bu, id_ke, id_dot, id_nl2] (WITHOUT merging into id_buke / id_dot_nl2).
        let turn1_msgs = vec![msg("system", &sys_content), msg("user", "Explain drift.")];
        let prompt1 = tok
            .apply_chat_template_with_config(&turn1_msgs, true, &cfg_a, false)
            .unwrap();
        let tail_ok = tok.encode_sync("ok", Some(false)).unwrap();
        let mut adopted_ssd_tokens = prompt1.clone();
        adopted_ssd_tokens.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
        adopted_ssd_tokens.extend_from_slice(&tail_ok);

        // Brand-new tokenizer after cold process restart (same vocabulary as `tok`,
        // completely empty `TurnTokenHistory`).
        let fresh_same_vocab = || {
            Qwen3Tokenizer::from_tokenizer(
                (*tok.inner()).clone(),
                Some(SIMPLE_CHATML_TEMPLATE.to_string()),
            )
            .unwrap()
        };
        let restarted = fresh_same_vocab();
        assert_eq!(restarted.seeded_jinja_len_for_test(), 0);
        assert_eq!(restarted.jinja_entries_len_for_test(), 0);

        // 1. Seed the adopted SSD anchor (lazy: must NOT materialize into jinja_entries yet).
        restarted.seed_adopted_turn_tokens(derived_salt_a, &adopted_ssd_tokens, false);
        assert_eq!(
            restarted.seeded_jinja_len_for_test(),
            1,
            "adopted Jinja entry must sit in lazy seeded queue at startup"
        );
        assert_eq!(
            restarted.jinja_entries_len_for_test(),
            0,
            "startup seeding must NOT eagerly decode full Jinja entries"
        );

        let turn2_msgs = vec![
            msg("system", &sys_content),
            msg("user", "Explain drift."),
            msg("assistant", "不可.\n\nok"),
            msg("user", &follow_full),
        ];

        // 2. Different cache_salt MUST NOT materialize or splice salt_a's seeded entry.
        let (other_salt_tokens, other_bps) = restarted
            .apply_chat_template_with_breakpoints(&turn2_msgs, true, &cfg_b, true)
            .unwrap();
        assert_eq!(
            restarted.seeded_jinja_len_for_test(),
            1,
            "unrelated salt lookup must leave salt_a's lazy entry untouched"
        );
        assert_eq!(restarted.jinja_entries_len_for_test(), 0);
        assert!(
            other_salt_tokens.contains(&id_buke) && other_salt_tokens.contains(&id_dot_nl2),
            "unrelated salt must fall back to merged BPE tokens"
        );
        assert_eq!(
            other_bps.len(),
            2,
            "expected [system BP1, post-reply user hint]"
        );

        // 3. Matching cache_salt lazily materializes ONCE, preserves exact split
        //    BPE tokens, and keeps prefix breakpoints aligned!
        let (warm_tokens, warm_bps) = restarted
            .apply_chat_template_with_breakpoints(&turn2_msgs, true, &cfg_a, true)
            .unwrap();
        assert_eq!(
            restarted.seeded_jinja_len_for_test(),
            0,
            "matching lookup must consume lazy entry once"
        );
        assert_eq!(
            restarted.jinja_entries_len_for_test(),
            1,
            "matching lookup must materialize entry into jinja_entries"
        );
        assert!(
            warm_tokens.starts_with(&adopted_ssd_tokens),
            "Turn 2 after cold restart must preserve exact adopted SSD split-BPE prefix"
        );
        assert!(
            !warm_tokens.contains(&id_buke) && !warm_tokens.contains(&id_dot_nl2),
            "spliced Turn 2 must NOT merge ['不','可'] or ['.','\\n\\n']"
        );
        assert_eq!(warm_bps.len(), 2);
        assert_eq!(
            warm_bps[0], other_bps[0],
            "static system-message prefix breakpoint must stay identical across splice"
        );
        // Two split BPE pairs add +2 tokens before the post-reply hint!
        assert_eq!(
            warm_bps[1],
            other_bps[1] + 2,
            "post-reply breakpoint must shift by exactly +2 split tokens"
        );
        assert!(
            restarted
                .decode_sync(&warm_tokens[warm_bps[1] as usize..], false)
                .unwrap()
                .starts_with("question."),
            "post-reply breakpoint must point right before 'question.'"
        );
        assert_eq!(
            restarted.decode_sync(&warm_tokens, false).unwrap(),
            restarted.decode_sync(&other_salt_tokens, false).unwrap(),
            "spliced Turn 2 must decode to the exact same text as cold BPE"
        );

        // 4. Short (< 64 bytes) adopted prompt also matches cleanly.
        let short_tok = fresh_same_vocab();
        let short_cfg = ChatConfig {
            cache_salt: Some("salt-a".to_string()),
            ..Default::default()
        };
        let short_t1 = vec![msg("user", "hi")];
        let short_p1 = short_tok
            .apply_chat_template_with_config(&short_t1, true, &short_cfg, false)
            .unwrap();
        let mut short_adopted = short_p1.clone();
        short_adopted.extend_from_slice(&[id_bu, id_ke]);
        assert!(
            short_tok.decode_sync(&short_adopted, false).unwrap().len() < HEADER_HASH_BYTES,
            "short adopted entry must be < HEADER_HASH_BYTES bytes"
        );
        short_tok.seed_adopted_turn_tokens(derived_salt_a, &short_adopted, false);
        let short_t2 = vec![
            msg("user", "hi"),
            msg("assistant", "不可"),
            msg("user", "next"),
        ];
        let (short_warm, _) = short_tok
            .apply_chat_template_with_breakpoints(&short_t2, true, &short_cfg, true)
            .unwrap();
        assert!(
            short_warm.starts_with(&short_adopted),
            "short (<64 byte) adopted SSD prompt must still splice exact split BPE tokens"
        );

        // 5. Inkling2 direct adopted seeding (zero decode at startup) + cache_salt isolation.
        let ink_tok = fresh_same_vocab();
        let prefix = ink_tok.encode_sync("hdr:", Some(false)).unwrap();
        let mut ink_adopted = prefix.clone();
        ink_adopted.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
        ink_tok.seed_adopted_turn_tokens(salt_a, &ink_adopted, true);
        assert_eq!(
            ink_tok.seeded_jinja_len_for_test(),
            0,
            "Inkling2 seeding must go directly into inkling2_entries"
        );
        let (matched, _) = ink_tok
            .match_inkling2_assistant_block(salt_a, &prefix, "不可.\n\n", false)
            .unwrap()
            .expect("Inkling2 adopted entry must recover split BPE assistant block");
        assert_eq!(matched, vec![id_bu, id_ke, id_dot, id_nl2]);
        assert!(
            ink_tok
                .match_inkling2_assistant_block(salt_b, &prefix, "不可.\n\n", false)
                .unwrap()
                .is_none(),
            "Inkling2 adopted entry must respect cache_salt isolation"
        );

        // 6. `clear_turn_token_history()` (`ResetScope::Command`) purges lazy seeded,
        //    materialized Jinja, and Inkling2 adopted entries.
        restarted.seed_adopted_turn_tokens(derived_salt_b, &adopted_ssd_tokens, false);
        assert_eq!(restarted.seeded_jinja_len_for_test(), 1);
        assert_eq!(restarted.jinja_entries_len_for_test(), 1);
        restarted.clear_turn_token_history();
        assert_eq!(restarted.seeded_jinja_len_for_test(), 0);
        assert_eq!(restarted.jinja_entries_len_for_test(), 0);
        let (after_clear, _) = restarted
            .apply_chat_template_with_breakpoints(&turn2_msgs, true, &cfg_a, true)
            .unwrap();
        assert!(
            after_clear.contains(&id_buke) && after_clear.contains(&id_dot_nl2),
            "after clear_turn_token_history(), adopted entries must be purged"
        );
        ink_tok.clear_turn_token_history();
        assert!(
            ink_tok
                .match_inkling2_assistant_block(salt_a, &prefix, "不可.\n\n", false)
                .unwrap()
                .is_none(),
            "after clear_turn_token_history(), Inkling2 adopted entries must be purged"
        );
    }

    /// Round 2 Finding 1: When multiple seeded Jinja anchors share a 64-byte
    /// system preamble and their combined expanded size exceeds the
    /// `jinja_entries` byte budget, lookup must score seeds non-destructively
    /// without draining & evicting the older matching seed, must promote ONLY
    /// the single winning seed into `jinja_entries`, and must leave all unused
    /// same-header seeds intact in `seeded_jinja_entries` for future turns.
    #[test]
    fn seeded_common_header_batch_exceeding_history_budget_preserves_older_match_and_unused_seeds()
    {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), (".", "\n\n")]);
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
        let id_dot = tok.inner().token_to_id(&byte_level_str(".")).unwrap();
        let id_nl2 = tok.inner().token_to_id(&byte_level_str("\n\n")).unwrap();
        let id_dot_nl2 = tok.inner().token_to_id(&byte_level_str(".\n\n")).unwrap();

        let shared_sys = "S".repeat(256);
        assert!(shared_sys.len() >= HEADER_HASH_BYTES);

        let cfg = ChatConfig {
            cache_salt: Some("shared-preamble-salt".to_string()),
            ..Default::default()
        };
        let derived_salt = crate::engine::params::cache_salt(cfg.cache_salt.as_deref());

        let make_seed = |user_tag: &str, reply_tail: &str| -> Vec<u32> {
            let prompt = tok
                .apply_chat_template_with_config(
                    &[msg("system", &shared_sys), msg("user", user_tag)],
                    true,
                    &cfg,
                    false,
                )
                .unwrap();
            let mut adopted = prompt;
            adopted.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
            adopted.extend_from_slice(&tok.encode_sync(reply_tail, Some(false)).unwrap());
            adopted
        };

        let seed_a = make_seed("conversation-alpha-question", "alpha-done");
        let seed_b = make_seed("conversation-bravo-question", "bravo-done");
        let seed_c = make_seed("conversation-charlie-question", "charlie-done");

        // Compute the exact expanded size of a single materialized entry so we
        // can set the test budget to hold 1 expanded entry while 2+ exceed it.
        let (decoded_a, offsets_a, clean_a) =
            decode_generated_with_offsets(tok.inner(), 0, &seed_a).expect("decode seed_a");
        let single_expanded_bytes = decoded_a.len()
            + seed_a.len() * std::mem::size_of::<u32>()
            + offsets_a.len() * (2 * std::mem::size_of::<u32>())
            + clean_a.len();
        let one_entry_budget = single_expanded_bytes + 64;
        assert!(
            one_entry_budget < single_expanded_bytes * 2,
            "budget must fit 1 expanded entry while 2+ entries overflow and evict"
        );

        let fresh_same_vocab = || {
            Qwen3Tokenizer::from_tokenizer(
                (*tok.inner()).clone(),
                Some(SIMPLE_CHATML_TEMPLATE.to_string()),
            )
            .unwrap()
        };

        // 1. Seed older conv A first, followed by newer same-header convs B & C.
        let restarted = fresh_same_vocab();
        restarted.set_max_history_bytes_for_test(Some(one_entry_budget));
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_a, false);
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_b, false);
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_c, false);
        assert_eq!(restarted.seeded_jinja_len_for_test(), 3);
        assert_eq!(restarted.jinja_entries_len_for_test(), 0);

        // Look up Turn 2 of the OLDEST seed (conv A): must select & splice A
        // without being evicted by B/C, and leave B and C intact in seeds!
        let conv_a_t2 = vec![
            msg("system", &shared_sys),
            msg("user", "conversation-alpha-question"),
            msg("assistant", "不可.\n\nalpha-done"),
            msg("user", "follow-up-alpha"),
        ];
        let (warm_a, _) = restarted
            .apply_chat_template_with_breakpoints(&conv_a_t2, true, &cfg, true)
            .unwrap();
        assert!(
            warm_a.starts_with(&seed_a),
            "older matching seed A must be spliced without eviction by newer same-header seeds B/C"
        );
        assert!(
            !warm_a.contains(&id_buke) && !warm_a.contains(&id_dot_nl2),
            "spliced conv A must preserve split BPE tokens"
        );
        assert_eq!(
            restarted.seeded_jinja_len_for_test(),
            2,
            "unused same-header seeds B and C must remain in seeded_jinja_entries"
        );
        assert_eq!(
            restarted.jinja_entries_len_for_test(),
            1,
            "only the single winning seed A may be promoted into jinja_entries"
        );

        // 2. Subsequent lookup for conv A again hits the materialized entry in
        //    `jinja_entries` and MUST NOT consume B or C from `seeded_jinja_entries`.
        let (warm_a_again, _) = restarted
            .apply_chat_template_with_breakpoints(&conv_a_t2, true, &cfg, true)
            .unwrap();
        assert!(warm_a_again.starts_with(&seed_a));
        assert_eq!(
            restarted.seeded_jinja_len_for_test(),
            2,
            "already-better jinja_entries match must leave remaining seeds untouched"
        );

        // 3. Subsequent lookup for unused same-header conv B still finds B in
        //    `seeded_jinja_entries`, splices exact split tokens, and leaves C!
        let conv_b_t2 = vec![
            msg("system", &shared_sys),
            msg("user", "conversation-bravo-question"),
            msg("assistant", "不可.\n\nbravo-done"),
            msg("user", "follow-up-bravo"),
        ];
        let (warm_b, _) = restarted
            .apply_chat_template_with_breakpoints(&conv_b_t2, true, &cfg, true)
            .unwrap();
        assert!(
            warm_b.starts_with(&seed_b),
            "unused same-header seed B must still match and splice on a later turn"
        );
        assert!(!warm_b.contains(&id_buke) && !warm_b.contains(&id_dot_nl2));
        assert_eq!(
            restarted.seeded_jinja_len_for_test(),
            1,
            "only seed C should remain in seeded_jinja_entries"
        );
        assert_eq!(restarted.jinja_entries_len_for_test(), 1);

        // 4. Subsequent lookup for conv C still matches from `seeded_jinja_entries`.
        let conv_c_t2 = vec![
            msg("system", &shared_sys),
            msg("user", "conversation-charlie-question"),
            msg("assistant", "不可.\n\ncharlie-done"),
            msg("user", "follow-up-charlie"),
        ];
        let (warm_c, _) = restarted
            .apply_chat_template_with_breakpoints(&conv_c_t2, true, &cfg, true)
            .unwrap();
        assert!(
            warm_c.starts_with(&seed_c),
            "unused same-header seed C must still match and splice on a later turn"
        );
        assert!(!warm_c.contains(&id_buke) && !warm_c.contains(&id_dot_nl2));
        assert_eq!(restarted.seeded_jinja_len_for_test(), 0);

        // 5. Even when a single expanded winning seed exceeds `max_history_bytes`,
        //    the current turn still splices directly using the winning entry in hand.
        let tiny_cap = fresh_same_vocab();
        tiny_cap.set_max_history_bytes_for_test(Some(single_expanded_bytes / 2));
        tiny_cap.seed_adopted_turn_tokens(derived_salt, &seed_a, false);
        let (warm_oversize, _) = tiny_cap
            .apply_chat_template_with_breakpoints(&conv_a_t2, true, &cfg, true)
            .unwrap();
        assert!(
            warm_oversize.starts_with(&seed_a),
            "winning seed exceeding history budget must still splice for the current turn"
        );
        assert_eq!(tiny_cap.seeded_jinja_len_for_test(), 0);
        assert_eq!(tiny_cap.jinja_entries_len_for_test(), 0);
    }

    /// Round 3 Finding 1: Same-header `seeded_jinja_entries` scoring must stop
    /// at the first diverging byte (and skip already-verified `ByteLevel`
    /// prefixes) without running `decode_generated_with_offsets` on losing
    /// seeds or on warm requests where a materialized `jinja_entries` entry
    /// already wins. Non-`ByteLevel` (`Metaspace`) tokenizers must still score
    /// accurately without applying the `ByteLevel` skip shortcut.
    #[test]
    fn seeded_prefix_only_scoring_skips_losing_materializations_and_reuses_verified_prefixes() {
        let reset_counters = || {
            SEED_FULL_MATERIALIZATIONS.with(|c| c.set(0));
            SEED_STREAM_STEPS.with(|c| c.set(0));
        };
        let get_counters = || {
            (
                SEED_FULL_MATERIALIZATIONS.with(std::cell::Cell::get),
                SEED_STREAM_STEPS.with(std::cell::Cell::get),
            )
        };

        // Part 1: ByteLevel tokenizer with 4 same-header seeds sharing a long
        // system preamble and each carrying a long distinct conversation body.
        {
            let tok =
                build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), (".", "\n\n")]);
            assert!(is_context_free_byte_level_decoder(tok.inner()));
            let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
            let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
            let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
            let id_dot = tok.inner().token_to_id(&byte_level_str(".")).unwrap();
            let id_nl2 = tok.inner().token_to_id(&byte_level_str("\n\n")).unwrap();
            let id_dot_nl2 = tok.inner().token_to_id(&byte_level_str(".\n\n")).unwrap();

            let shared_sys = "S".repeat(512);
            let cfg = ChatConfig {
                cache_salt: Some("round3-fast-seed-salt".to_string()),
                ..Default::default()
            };
            let derived_salt = crate::engine::params::cache_salt(cfg.cache_salt.as_deref());

            let make_long_seed = |user_tag: &str, filler: char| -> Vec<u32> {
                let long_user = format!("{user_tag}:{}", filler.to_string().repeat(256));
                let prompt = tok
                    .apply_chat_template_with_config(
                        &[msg("system", &shared_sys), msg("user", &long_user)],
                        true,
                        &cfg,
                        false,
                    )
                    .unwrap();
                let mut adopted = prompt;
                adopted.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
                let long_reply = filler.to_string().repeat(256);
                adopted.extend_from_slice(&tok.encode_sync(&long_reply, Some(false)).unwrap());
                adopted
            };

            let seed_a = make_long_seed("alpha", 'A');
            let seed_b = make_long_seed("bravo", 'B');
            let seed_c = make_long_seed("charlie", 'C');
            let seed_d = make_long_seed("delta", 'D');

            let restarted = Qwen3Tokenizer::from_tokenizer(
                (*tok.inner()).clone(),
                Some(SIMPLE_CHATML_TEMPLATE.to_string()),
            )
            .unwrap();
            restarted.seed_adopted_turn_tokens(derived_salt, &seed_a, false);
            restarted.seed_adopted_turn_tokens(derived_salt, &seed_b, false);
            restarted.seed_adopted_turn_tokens(derived_salt, &seed_c, false);
            restarted.seed_adopted_turn_tokens(derived_salt, &seed_d, false);
            assert_eq!(restarted.seeded_jinja_len_for_test(), 4);

            let shared_sys_toks = tok
                .apply_chat_template_with_config(
                    &[msg("system", &shared_sys), msg("user", "")],
                    false,
                    &cfg,
                    false,
                )
                .unwrap()
                .len();

            // 1a. Cold Turn 2 matching seed A: ONLY seed A is fully materialized
            //     (`SEED_FULL_MATERIALIZATIONS == 1`). Seed A verifies its full
            //     1058-token span, seed B decodes `shared_sys` once and stops at
            //     divergence (publishing `shared_sys` into `verified_prefixes`),
            //     and seeds C/D skip `shared_sys` completely via `verified_prefixes`
            //     and stop in ~1-3 tokens each (never decoding their 500+ token bodies).
            let conv_a_t2 = vec![
                msg("system", &shared_sys),
                msg("user", &format!("alpha:{}", "A".repeat(256))),
                msg("assistant", &format!("不可.\n\n{}", "A".repeat(256))),
                msg("user", "next-question-alpha"),
            ];
            reset_counters();
            let (warm_a, _) = restarted
                .apply_chat_template_with_breakpoints(&conv_a_t2, true, &cfg, true)
                .unwrap();
            let (mat_1, steps_1) = get_counters();
            assert!(warm_a.starts_with(&seed_a));
            assert!(!warm_a.contains(&id_buke) && !warm_a.contains(&id_dot_nl2));
            assert_eq!(
                mat_1, 1,
                "only the single winning seed A may run decode_generated_with_offsets"
            );
            assert!(
                steps_1 < seed_a.len() + shared_sys_toks + 32,
                "losing seeds B/C/D must stop at divergence and C/D must reuse verified shared_sys prefix (steps={steps_1}, seed_a.len={}, shared_sys_toks={shared_sys_toks})",
                seed_a.len()
            );
            assert_eq!(restarted.seeded_jinja_len_for_test(), 3);
            assert_eq!(restarted.jinja_entries_len_for_test(), 1);

            // 1b. Warm Turn 3 of Conv A while B/C/D remain in `seeded_jinja_entries`:
            //     already-materialized `jinja_entries` wins -> ZERO full
            //     materializations and tiny stream steps via ByteLevel prefix skip!
            let conv_a_t3 = vec![
                msg("system", &shared_sys),
                msg("user", &format!("alpha:{}", "A".repeat(256))),
                msg("assistant", &format!("不可.\n\n{}", "A".repeat(256))),
                msg("user", "next-question-alpha"),
                msg("assistant", "ok"),
                msg("user", "third-question-alpha"),
            ];
            reset_counters();
            let (warm_a3, _) = restarted
                .apply_chat_template_with_breakpoints(&conv_a_t3, true, &cfg, true)
                .unwrap();
            let (mat_2, steps_2) = get_counters();
            assert!(warm_a3.starts_with(&seed_a));
            assert_eq!(
                mat_2, 0,
                "warm lookup where jinja_entries wins must perform ZERO seed materializations"
            );
            assert!(
                steps_2 <= 12,
                "ByteLevel prefix skip from existing_entry must stop losing seeds in ~1-2 tokens each (steps={steps_2})"
            );
            assert_eq!(restarted.seeded_jinja_len_for_test(), 3);

            // 1c. Exact full-text match (`existing_lcp == full_text.len()`):
            //     skips scoring ALL seeds completely (0 materializations, 0 steps)!
            let exact_text = restarted.decode_sync(&seed_a, false).unwrap();
            reset_counters();
            let (exact_ids, _) = restarted
                .encode_prompt_with_history(&exact_text, Some(derived_salt))
                .unwrap();
            let (mat_3, steps_3) = get_counters();
            assert_eq!(exact_ids, seed_a);
            assert_eq!(mat_3, 0);
            assert_eq!(
                steps_3, 0,
                "exact existing_lcp == full_text.len() must skip scoring all seeds"
            );
        }

        // Part 2: Non-ByteLevel tokenizer (`Metaspace` with `PrependScheme::First`):
        // must NOT apply the ByteLevel prefix-skip shortcut (which would wrongly
        // strip leading `▁` on a mid-sequence token), yet still stop at
        // divergence and materialize only the winning seed.
        {
            let tok = build_metaspace_tokenizer(PrependScheme::First);
            assert!(!is_context_free_byte_level_decoder(tok.inner()));
            let id_a = tok.inner().token_to_id("a").unwrap();
            let id_b = tok.inner().token_to_id("b").unwrap();
            let id_ab = tok.inner().token_to_id("ab").unwrap();
            let id_ms_a = tok.inner().token_to_id("\u{2581}a").unwrap();
            let derived_salt = 0x5EED_0002u64;

            // Plain Metaspace prompts using in-vocab chars (`c`, `b`, `a`, ` `)
            // starting with `▁` as token 0 so `PrependScheme::First` round-trips
            // cleanly while mid-sequence `▁` / `▁a` keep their leading space.
            let shared_preamble = "c ".repeat(40);
            let p_a = tok
                .encode_sync(&format!("{shared_preamble}c"), Some(false))
                .unwrap();
            let p_b = tok
                .encode_sync(&format!("{shared_preamble}b"), Some(false))
                .unwrap();
            let mut seed_a = p_a.clone();
            seed_a.extend_from_slice(&[id_ms_a, id_b, id_a, id_b]);
            let mut seed_b = p_b.clone();
            seed_b.extend_from_slice(&[id_ms_a, id_b, id_a, id_b]);
            assert_eq!(
                tok.decode_sync(&seed_a, false).unwrap(),
                format!("{shared_preamble}c abab")
            );

            let restarted = Qwen3Tokenizer::from_tokenizer(
                (*tok.inner()).clone(),
                Some(SIMPLE_CHATML_TEMPLATE.to_string()),
            )
            .unwrap();
            restarted.seed_adopted_turn_tokens(derived_salt, &seed_a, false);
            restarted.seed_adopted_turn_tokens(derived_salt, &seed_b, false);

            let query_a = format!("{shared_preamble}c abab c");
            reset_counters();
            let (warm_a, _) = restarted
                .encode_prompt_with_history(&query_a, Some(derived_salt))
                .unwrap();
            let (mat_ms_1, _) = get_counters();
            assert!(warm_a.starts_with(&seed_a));
            assert!(!warm_a.contains(&id_ab));
            assert_eq!(
                mat_ms_1, 1,
                "Metaspace lookup must materialize only winning seed A"
            );
            assert_eq!(restarted.seeded_jinja_len_for_test(), 1);

            // Warm repeat lookup triggers ZERO seed materializations.
            reset_counters();
            let (warm_a2, _) = restarted
                .encode_prompt_with_history(&query_a, Some(derived_salt))
                .unwrap();
            let (mat_ms_2, _) = get_counters();
            assert!(warm_a2.starts_with(&seed_a));
            assert_eq!(mat_ms_2, 0);
            assert_eq!(restarted.seeded_jinja_len_for_test(), 1);
        }
    }

    /// Round 4 Finding 3: When a `ByteLevel` seed's final token decodes to valid
    /// leading UTF-8 bytes followed by an incomplete UTF-8 lead byte
    /// (e.g. `"ok\u{FFFD}"`), `DecodeStream::step` buffers the token (`Ok(None)`).
    /// `score_seed_prefix_bytes` must still credit the valid leading `"ok"` bytes
    /// toward `lcp_bytes` while keeping `verified_clean_toks` at the prior clean
    /// token boundary, so the seed beats an incumbent that only matched up to the
    /// prior boundary and wins selection.
    #[test]
    fn seed_scoring_credits_valid_leading_bytes_before_buffered_utf8_tail() {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), ("ok不", "!")]);
        assert!(is_context_free_byte_level_decoder(tok.inner()));

        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
        // `ensure_piece("ok不")` registers the progressive 3-byte merge
        // `[b'o', b'k', 0xE4]` whose ByteLevel decode is `"ok\u{FFFD}"`.
        let ok_lead_sym: String = byte_level_str("ok不").chars().take(3).collect();
        let id_ok_lead = tok
            .inner()
            .token_to_id(&ok_lead_sym)
            .expect("ok + UTF-8 lead byte token must exist");
        assert_eq!(tok.decode_sync(&[id_ok_lead], false).unwrap(), "ok\u{FFFD}");
        let mut ds = tok.inner().decode_stream(false);
        assert_eq!(
            ds.step(id_ok_lead).unwrap(),
            None,
            "DecodeStream must buffer trailing incomplete UTF-8 token"
        );

        let salt = 0x5EED_0004u64;
        let shared_sys = "S".repeat(HEADER_HASH_BYTES);
        let base_toks = tok.encode_sync(&shared_sys, Some(false)).unwrap();
        let incumbent_text = format!("{shared_sys}不可");
        let mut incumbent_toks = base_toks.clone();
        incumbent_toks.push(id_buke);
        assert_eq!(
            tok.decode_sync(&incumbent_toks, false).unwrap(),
            incumbent_text
        );

        let mut seed_toks = base_toks.clone();
        seed_toks.extend_from_slice(&[id_bu, id_ke, id_ok_lead]);
        assert_eq!(
            tok.decode_sync(&seed_toks, false).unwrap(),
            format!("{incumbent_text}ok\u{FFFD}")
        );

        let query = format!("{incumbent_text}ok world");

        // Direct unit check on `score_seed_prefix_bytes` (both from 0 and with
        // a ByteLevel prefix skip): `lcp_bytes` must include `"ok"` (+2 bytes),
        // while `verified_clean_toks` / `verified_clean_bytes` stay at the prior
        // clean boundary before `id_ok_lead`.
        let score_full = score_seed_prefix_bytes(tok.inner(), &seed_toks, &query, 0, 0);
        assert_eq!(score_full.lcp_bytes, incumbent_text.len() + 2);
        assert_eq!(score_full.verified_clean_toks, seed_toks.len() - 1);
        assert_eq!(score_full.verified_clean_bytes, incumbent_text.len());

        let score_skipped = score_seed_prefix_bytes(
            tok.inner(),
            &seed_toks,
            &query,
            base_toks.len(),
            shared_sys.len(),
        );
        assert_eq!(score_skipped.lcp_bytes, incumbent_text.len() + 2);
        assert_eq!(score_skipped.verified_clean_toks, seed_toks.len() - 1);
        assert_eq!(score_skipped.verified_clean_bytes, incumbent_text.len());

        // End-to-end selection: materialize the shorter incumbent first so it
        // lives in `jinja_entries`, then seed `seed_toks` and query `query`.
        // `seed_toks` must beat the incumbent (+2 bytes from `"ok"`), materialize
        // once, win selection, and preserve the split `[id_bu, id_ke]` prefix.
        let restarted = Qwen3Tokenizer::from_tokenizer(
            (*tok.inner()).clone(),
            Some(SIMPLE_CHATML_TEMPLATE.to_string()),
        )
        .unwrap();
        restarted.seed_adopted_turn_tokens(salt, &incumbent_toks, false);
        let (incumbent_out, _) = restarted
            .encode_prompt_with_history(&incumbent_text, Some(salt))
            .unwrap();
        assert_eq!(incumbent_out, incumbent_toks);
        assert_eq!(restarted.jinja_entries_len_for_test(), 1);
        assert_eq!(restarted.seeded_jinja_len_for_test(), 0);

        restarted.seed_adopted_turn_tokens(salt, &seed_toks, false);
        assert_eq!(restarted.seeded_jinja_len_for_test(), 1);

        SEED_FULL_MATERIALIZATIONS.with(|c| c.set(0));
        let (warm, _) = restarted
            .encode_prompt_with_history(&query, Some(salt))
            .unwrap();
        assert_eq!(
            SEED_FULL_MATERIALIZATIONS.with(std::cell::Cell::get),
            1,
            "buffered-tail seed must beat incumbent and materialize once"
        );
        assert_eq!(
            restarted.seeded_jinja_len_for_test(),
            0,
            "winning seed must be promoted out of seeded_jinja_entries"
        );
        assert!(
            warm.starts_with(&seed_toks[..seed_toks.len() - 1]),
            "winning seed must splice its split [id_bu, id_ke] prefix up to the clean boundary"
        );
        assert!(
            !warm.contains(&id_buke),
            "incumbent's merged id_buke must not win over the longer seed"
        );
        assert_eq!(tok.decode_sync(&warm, false).unwrap(), query);
    }

    #[test]
    fn contiguous_sha256_hash_tokens_and_stashed_prompt_hash_roundtrip() {
        let reference_hash = |tokens: &[u32]| -> u64 {
            let mut hasher = Sha256::new();
            hasher.update((tokens.len() as u64).to_le_bytes());
            for &t in tokens {
                hasher.update(t.to_le_bytes());
            }
            let digest = hasher.finalize();
            let mut out = [0u8; 8];
            out.copy_from_slice(&digest[..8]);
            u64::from_le_bytes(out)
        };

        for len in [0usize, 1, 2, 7, 64, 1025] {
            let tokens: Vec<u32> = (0..len as u32)
                .map(|i| i.wrapping_mul(2654435761) ^ 0xA5A5_5A5A)
                .collect();
            assert_eq!(
                hash_tokens(&tokens),
                reference_hash(&tokens),
                "contiguous hash_tokens must match per-element reference for len={len}"
            );
        }

        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
        let salt = crate::engine::params::cache_salt(Some("stash-hash-test"));
        let (tokens, _) = tok
            .encode_prompt_with_history("<|im_start|>user\nhello<|im_end|>", Some(salt))
            .unwrap();
        assert!(
            LAST_STASHED_PROMPT_HASH
                .with(std::cell::Cell::get)
                .is_some_and(|s| s.tokens_ptr == tokens.as_ptr() as usize
                    && s.tokens_len == tokens.len()
                    && s.cache_salt == salt
                    && s.prompt_hash == hash_tokens(&tokens)),
            "encode_prompt_with_history must stash prompt hash for the returned Vec"
        );

        let pin = tok
            .pin_pending_prompt(salt, &tokens)
            .expect("pin must succeed using stashed hash");
        assert!(
            LAST_STASHED_PROMPT_HASH
                .with(std::cell::Cell::get)
                .is_none(),
            "pin_pending_prompt must consume LAST_STASHED_PROMPT_HASH via .take()"
        );
        drop(pin);

        // Encoding again then clearing history drops the stashed slot.
        let (_tokens2, _) = tok
            .encode_prompt_with_history("<|im_start|>user\nworld<|im_end|>", Some(salt))
            .unwrap();
        assert!(
            LAST_STASHED_PROMPT_HASH
                .with(std::cell::Cell::get)
                .is_some()
        );
        tok.clear_turn_token_history();
        assert!(
            LAST_STASHED_PROMPT_HASH
                .with(std::cell::Cell::get)
                .is_none()
        );
    }
}
