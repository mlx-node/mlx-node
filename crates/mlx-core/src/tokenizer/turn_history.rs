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
pub const MAX_PENDING_PROMPTS: usize = 64;
/// Total approximate heap byte budget for completed turn history entries
/// (`jinja_entries` + `inkling2_entries`), isolated from in-flight active turns.
const MAX_HISTORY_BYTES: usize = 64 * 1024 * 1024;
/// Total approximate heap byte budget for lazy adopted Jinja entries.
const MAX_SEEDED_JINJA_BYTES: usize = 8 * 1024 * 1024;
/// Total approximate heap byte budget for unpinned transient pending prompts.
const MAX_PENDING_BYTES: usize = 8 * 1024 * 1024;
/// Total approximate heap byte budget for active in-flight pinned turns.
pub const MAX_ACTIVE_PINNED_BYTES: usize = 64 * 1024 * 1024;
/// Prefix byte length hashed for O(1) Jinja candidate prefiltering.
pub const HEADER_HASH_BYTES: usize = 64;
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
pub type PendingKey = (u64, u64, usize, u64);

/// Refcounted active-turn slot protecting an in-flight turn's prompt metadata
/// from eviction by concurrent renders until completion or cancellation.
#[derive(Debug)]
pub struct ActivePromptSlot {
    pub refcount: usize,
    pub entry: Arc<PendingRenderedPrompt>,
}

/// RAII pin held by an admitted in-flight turn (`AdmittedPagedTurn` /
/// `ScheduledTurn`) so later renders cannot evict its prompt metadata while
/// the turn is still queued, prefilling, preempted, or decoding, and so turn
/// completion binds back to this exact turn's rendered spelling.
#[derive(Debug)]
pub struct PendingPromptPin {
    history: Arc<Mutex<TurnTokenHistory>>,
    pub key: PendingKey,
}

impl Drop for PendingPromptPin {
    fn drop(&mut self) {
        let mut guard = self.history.lock().unwrap_or_else(|e| e.into_inner());
        guard.unpin_active(self.key);
    }
}

/// Pin disposition passed to [`Qwen3Tokenizer::record_turn_token_history_with_pin`].
#[derive(Clone, Copy, Debug)]
pub enum TurnHistoryPin<'a> {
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
    pub fn from_option(pin: Option<&'a PendingPromptPin>) -> Self {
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
pub struct PendingPinScope {
    prev: Option<ScopePinState>,
}

impl PendingPinScope {
    pub fn enter(tokenizer: &Qwen3Tokenizer, pin: Option<&PendingPromptPin>) -> Self {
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
pub struct PendingRenderedPrompt {
    pub prompt_hash: u64,
    pub cache_salt: u64,
    pub text_hash: u64,
    pub text: String,
    pub prompt_ids_len: usize,
    pub offsets: Vec<(u32, u32)>,
    pub clean_split: Vec<bool>,
    /// Byte index of the first recorded generated token when this prompt itself
    /// spliced an earlier turn (`None` for a cold Turn 1 prompt, in which case
    /// `first_gen_byte` becomes `text.len()` on completion).
    pub first_gen_byte: Option<usize>,
    pub approx_bytes: usize,
    pub access_seq: u64,
}

impl PendingRenderedPrompt {
    pub fn key(&self) -> PendingKey {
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
pub struct JinjaTurnEntry {
    cache_salt: u64,
    /// Hash of the first [`HEADER_HASH_BYTES`] bytes of `full_text` when
    /// `first_gen_byte >= HEADER_HASH_BYTES`; `None` for tiny prompts so
    /// partial-prefix matches before byte 64 are never missed.
    header_hash: Option<u64>,
    full_text: String,
    first_gen_byte: usize,
    pub tokens: Vec<u32>,
    offsets: Vec<(u32, u32)>,
    clean_split: Vec<bool>,
    approx_bytes: usize,
    access_seq: u64,
    inserted_gen: u64,
}

/// Completed Inkling2 turn stored for subsequent assistant-block matching.
#[derive(Debug)]
struct Inkling2TurnEntry {
    cache_salt: u64,
    tokens: Vec<u32>,
    approx_bytes: usize,
    access_seq: u64,
    inserted_gen: u64,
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
    inserted_gen: u64,
}

/// Scoped snapshot of [`TurnTokenHistory`] taken before off-thread prerendering
/// so admission can verify freshness without unrelated concurrent sessions
/// invalidating each other's prerendered prompts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TurnHistorySnapshot {
    pub clear_gen: u64,
    pub history_gen: u64,
    pub salt_gen: u64,
    pub salt_evict_gen: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SaltGenState {
    last_mut_gen: u64,
    last_evict_gen: u64,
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
pub struct TurnTokenHistory {
    pub pending_prompts: VecDeque<Arc<PendingRenderedPrompt>>,
    pub active_prompts: HashMap<PendingKey, ActivePromptSlot>,
    pub jinja_entries: VecDeque<Arc<JinjaTurnEntry>>,
    seeded_jinja_entries: VecDeque<SeededAdoptedJinjaEntry>,
    inkling2_entries: VecDeque<Arc<Inkling2TurnEntry>>,
    pending_bytes: usize,
    pub active_bytes: usize,
    history_bytes: usize,
    seeded_jinja_bytes: usize,
    next_seq: u64,
    next_seed_id: u64,
    clear_gen: u64,
    history_gen: u64,
    /// Per-`cache_salt` latest `history_gen` at which an entry for that salt
    /// was inserted, seeded, or evicted (bounded to avoid unbounded growth
    /// across short-lived salts).
    salt_gens: HashMap<u64, SaltGenState>,
    #[cfg(any(test, feature = "test-hooks"))]
    max_history_bytes_override: Option<usize>,
}

impl TurnTokenHistory {
    fn max_history_bytes(&self) -> usize {
        #[cfg(any(test, feature = "test-hooks"))]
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

    fn ensure_salt_gens_capacity(&mut self, cache_salt: u64) {
        const MAX_SALT_GENS: usize = 512;
        if self.salt_gens.len() >= MAX_SALT_GENS && !self.salt_gens.contains_key(&cache_salt) {
            let mut live_salts = std::collections::HashSet::new();
            for entry in &self.jinja_entries {
                live_salts.insert(entry.cache_salt);
            }
            for entry in &self.inkling2_entries {
                live_salts.insert(entry.cache_salt);
            }
            for entry in &self.seeded_jinja_entries {
                live_salts.insert(entry.cache_salt);
            }
            for key in self.active_prompts.keys() {
                live_salts.insert(key.1);
            }
            let before = self.salt_gens.len();
            self.salt_gens.retain(|salt, _| live_salts.contains(salt));
            if self.salt_gens.len() < before {
                // Pruning dropped per-salt generation history; bump `clear_gen`
                // so no in-flight prerender can misread a pruned salt as unchanged.
                self.clear_gen = self.clear_gen.wrapping_add(1);
            }
        }
    }

    fn bump_salt_gen(&mut self, cache_salt: u64) {
        self.ensure_salt_gens_capacity(cache_salt);
        let state = self.salt_gens.entry(cache_salt).or_default();
        state.last_mut_gen = self.history_gen;
    }

    fn bump_salt_evict_gen(&mut self, cache_salt: u64) {
        self.ensure_salt_gens_capacity(cache_salt);
        let state = self.salt_gens.entry(cache_salt).or_default();
        state.last_mut_gen = self.history_gen;
        state.last_evict_gen = self.history_gen;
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
        self.salt_gens.clear();
    }

    fn evict_history_to_budget(&mut self, incoming_bytes: usize, evicted_salts: &mut Vec<u64>) {
        let max_history_bytes = self.max_history_bytes();
        while self.history_bytes.saturating_add(incoming_bytes) > max_history_bytes {
            let j_seq = self.jinja_entries.front().map(|e| e.access_seq);
            let i_seq = self.inkling2_entries.front().map(|e| e.access_seq);

            match (j_seq, i_seq) {
                (Some(js), Some(is)) if js <= is => {
                    if let Some(old) = self.jinja_entries.pop_front() {
                        self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
                        evicted_salts.push(old.cache_salt);
                    }
                }
                (Some(_), Some(_)) | (None, Some(_)) => {
                    if let Some(old) = self.inkling2_entries.pop_front() {
                        self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
                        evicted_salts.push(old.cache_salt);
                    }
                }
                (Some(_), None) => {
                    if let Some(old) = self.jinja_entries.pop_front() {
                        self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
                        evicted_salts.push(old.cache_salt);
                    }
                }
                (None, None) => break,
            }
        }
    }

    pub fn stash_pending(&mut self, mut entry: PendingRenderedPrompt) {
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
        let mut evicted_salts = Vec::new();
        if let Some(pos) = self.jinja_entries.iter().position(|e| {
            e.cache_salt == entry.cache_salt
                && e.full_text == entry.full_text
                && e.tokens == entry.tokens
        }) && let Some(old) = self.jinja_entries.remove(pos)
        {
            self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
            if old.first_gen_byte != entry.first_gen_byte {
                evicted_salts.push(old.cache_salt);
            }
        }
        while self.jinja_entries.len() >= MAX_JINJA_ENTRIES {
            if let Some(old) = self.jinja_entries.pop_front() {
                self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
                evicted_salts.push(old.cache_salt);
            }
        }
        self.evict_history_to_budget(entry.approx_bytes, &mut evicted_salts);
        let salt = entry.cache_salt;
        entry.access_seq = self.next_access_seq();
        self.history_gen = self.history_gen.wrapping_add(1);
        entry.inserted_gen = self.history_gen;
        self.history_bytes = self.history_bytes.saturating_add(entry.approx_bytes);
        let arc = Arc::new(entry);
        self.jinja_entries.push_back(Arc::clone(&arc));
        for evicted_salt in evicted_salts {
            self.bump_salt_evict_gen(evicted_salt);
        }
        self.bump_salt_gen(salt);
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
        let mut evicted_salts = Vec::new();
        while self.inkling2_entries.len() >= MAX_INKLING2_ENTRIES {
            if let Some(old) = self.inkling2_entries.pop_front() {
                self.history_bytes = self.history_bytes.saturating_sub(old.approx_bytes);
                evicted_salts.push(old.cache_salt);
            }
        }
        self.evict_history_to_budget(entry.approx_bytes, &mut evicted_salts);
        let salt = entry.cache_salt;
        entry.access_seq = self.next_access_seq();
        self.history_gen = self.history_gen.wrapping_add(1);
        entry.inserted_gen = self.history_gen;
        self.history_bytes = self.history_bytes.saturating_add(entry.approx_bytes);
        self.inkling2_entries.push_back(Arc::new(entry));
        for evicted_salt in evicted_salts {
            self.bump_salt_evict_gen(evicted_salt);
        }
        self.bump_salt_gen(salt);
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
        let mut evicted_salts = Vec::new();
        while self.seeded_jinja_entries.len() >= MAX_SEEDED_JINJA_ENTRIES
            || self.seeded_jinja_bytes.saturating_add(entry.approx_bytes) > MAX_SEEDED_JINJA_BYTES
        {
            let Some(old) = self.seeded_jinja_entries.pop_front() else {
                break;
            };
            self.seeded_jinja_bytes = self.seeded_jinja_bytes.saturating_sub(old.approx_bytes);
            evicted_salts.push(old.cache_salt);
        }
        let salt = entry.cache_salt;
        entry.seed_id = self.next_seed_id();
        self.history_gen = self.history_gen.wrapping_add(1);
        entry.inserted_gen = self.history_gen;
        self.seeded_jinja_bytes = self.seeded_jinja_bytes.saturating_add(entry.approx_bytes);
        self.seeded_jinja_entries.push_back(entry);
        for evicted_salt in evicted_salts {
            self.bump_salt_evict_gen(evicted_salt);
        }
        self.bump_salt_gen(salt);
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
            self.history_gen = self.history_gen.wrapping_add(1);
            self.bump_salt_evict_gen(old.cache_salt);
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

pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(out)
}

pub fn hash_tokens(tokens: &[u32]) -> u64 {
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
pub fn offsets_and_clean_split_from_encode(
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
pub fn decode_generated_with_offsets(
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

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    pub static SEED_FULL_MATERIALIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub static SEED_STREAM_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns `true` when `tokenizer`'s decoder is pure `ByteLevel`, whose
/// `decode_chain` concatenates independent per-token byte mappings and applies
/// `String::from_utf8_lossy` with zero positional or leading-space state once
/// pending UTF-8 bytes are flushed (`!decoded.ends_with('\u{FFFD}')`).
pub fn is_context_free_byte_level_decoder(tokenizer: &Tokenizer) -> bool {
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
pub struct SeedPrefixScore {
    pub lcp_bytes: usize,
    pub verified_clean_toks: usize,
    pub verified_clean_bytes: usize,
}

/// Stream-score `seed_tokens` against `full_text` using `DecodeStream(false)`,
/// stopping at the first diverging UTF-8 byte without building `decoded_text`,
/// `offsets`, or `clean_split`.
///
/// When `skip_toks > 0`, the caller must have already verified that
/// `is_context_free_byte_level_decoder(tokenizer)` is true and that
/// `tokenizer.decode(&seed_tokens[..skip_toks], false)` equals
/// `&full_text[..start_byte]` with zero pending UTF-8 bytes.
pub fn score_seed_prefix_bytes(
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
        #[cfg(any(test, feature = "test-hooks"))]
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
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn turn_history_generation(&self) -> u64 {
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .history_gen
    }

    /// Snapshot scoped `TurnTokenHistory` generations for `cache_salt` before
    /// off-thread prompt rendering.
    pub(crate) fn turn_history_snapshot(&self, cache_salt: u64) -> TurnHistorySnapshot {
        let guard = self.turn_history.lock().unwrap_or_else(|e| e.into_inner());
        let salt_state = guard
            .salt_gens
            .get(&cache_salt)
            .copied()
            .unwrap_or_default();
        TurnHistorySnapshot {
            clear_gen: guard.clear_gen,
            history_gen: guard.history_gen,
            salt_gen: salt_state.last_mut_gen,
            salt_evict_gen: salt_state.last_evict_gen,
        }
    }

    /// Returns `true` when no `TurnTokenHistory` mutation since `snapshot`
    /// could alter how this prerendered prompt would be encoded inline.
    ///
    /// - Any `clear()` (`clear_gen` change) invalidates all prerenders.
    /// - Any eviction/removal of an entry for `cache_salt` (`salt_evict_gen`
    ///   change, including cross-salt shared-budget evictions) invalidates
    ///   prerenders for that salt.
    /// - Insertions on other `cache_salt` values that do not evict `cache_salt`
    ///   never affect this salt (O(1)).
    /// - Insertions on the same `cache_salt` (e.g. concurrent `c=4` lanes all
    ///   using default `cache_salt == 0`) without eviction only invalidate when
    ///   a newly inserted entry for this dialect could actually match this
    ///   prompt's prefix.
    pub(crate) fn is_prerender_history_fresh(
        &self,
        cache_salt: u64,
        is_inkling2: bool,
        snapshot: TurnHistorySnapshot,
        pending_pin: Option<&PendingPromptPin>,
    ) -> bool {
        let guard = self.turn_history.lock().unwrap_or_else(|e| e.into_inner());
        if guard.clear_gen != snapshot.clear_gen {
            return false;
        }
        let salt_state = guard
            .salt_gens
            .get(&cache_salt)
            .copied()
            .unwrap_or_default();
        if salt_state.last_evict_gen != snapshot.salt_evict_gen {
            return false;
        }
        if salt_state.last_mut_gen == snapshot.salt_gen {
            return true;
        }
        if is_inkling2 || self.is_tekken() {
            return !guard
                .inkling2_entries
                .iter()
                .any(|e| e.cache_salt == cache_salt && e.inserted_gen > snapshot.history_gen);
        }
        let rendered_text: Option<&str> = pending_pin
            .filter(|pin| Arc::ptr_eq(&pin.history, &self.turn_history))
            .and_then(|pin| guard.active_prompts.get(&pin.key))
            .map(|slot| slot.entry.text.as_str());
        let query_header = rendered_text.and_then(|text| {
            (text.len() >= HEADER_HASH_BYTES)
                .then(|| hash_bytes(&text.as_bytes()[..HEADER_HASH_BYTES]))
        });

        for seeded in &guard.seeded_jinja_entries {
            if seeded.cache_salt != cache_salt || seeded.inserted_gen <= snapshot.history_gen {
                continue;
            }
            let header_could_match = match (seeded.header_hash, query_header) {
                (Some(eh), Some(qh)) => eh == qh,
                _ => true,
            };
            if header_could_match {
                return false;
            }
        }

        for entry in &guard.jinja_entries {
            if entry.cache_salt != cache_salt || entry.inserted_gen <= snapshot.history_gen {
                continue;
            }
            let Some(full_text) = rendered_text else {
                return false;
            };
            if full_text.len() <= entry.first_gen_byte {
                continue;
            }
            if let Some(entry_header) = entry.header_hash
                && let Some(qh) = query_header
                && qh != entry_header
            {
                continue;
            }
            if longest_common_utf8_prefix_bytes(full_text, &entry.full_text) > entry.first_gen_byte
            {
                return false;
            }
        }

        true
    }

    /// Clear this thread's stashed prompt hash slot so pooled worker threads
    /// never retain a dangling `tokens_ptr` across tasks or early exits.
    pub(crate) fn clear_stashed_prompt_hash() {
        LAST_STASHED_PROMPT_HASH.with(|slot| slot.set(None));
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_stashed_prompt_hash_for_test() -> bool {
        LAST_STASHED_PROMPT_HASH
            .with(std::cell::Cell::get)
            .is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn stashed_prompt_hash_for_test() -> Option<(usize, usize, u64, u64)> {
        LAST_STASHED_PROMPT_HASH
            .with(std::cell::Cell::get)
            .map(|s| (s.tokens_ptr, s.tokens_len, s.cache_salt, s.prompt_hash))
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn clear_turn_token_history(&self) {
        self.clear_turn_token_history_inner();
    }

    /// Clear all stored multi-turn token histories and pending prompts (called
    /// on explicit `ChatCmd::ResetCaches` / `ResetScope::Command`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn clear_turn_token_history(&self) {
        self.clear_turn_token_history_inner();
    }

    fn clear_turn_token_history_inner(&self) {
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn seed_adopted_turn_tokens(
        &self,
        cache_salt: u64,
        tokens: &[u32],
        is_inkling2: bool,
    ) {
        self.seed_adopted_turn_tokens_inner(cache_salt, tokens, is_inkling2);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn seed_adopted_turn_tokens(&self, cache_salt: u64, tokens: &[u32], is_inkling2: bool) {
        self.seed_adopted_turn_tokens_inner(cache_salt, tokens, is_inkling2);
    }

    fn seed_adopted_turn_tokens_inner(&self, cache_salt: u64, tokens: &[u32], is_inkling2: bool) {
        if tokens.is_empty() {
            return;
        }
        if is_inkling2 || self.is_tekken() {
            let approx_bytes = std::mem::size_of_val(tokens);
            self.turn_history
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert_inkling2(Inkling2TurnEntry {
                    cache_salt,
                    tokens: tokens.to_vec(),
                    approx_bytes,
                    access_seq: 0,
                    inserted_gen: 0,
                });
            return;
        }
        let approx_bytes = std::mem::size_of_val(tokens);
        if approx_bytes > MAX_SEEDED_JINJA_BYTES {
            return;
        }
        let Some(hf) = self.tokenizer.as_hf() else {
            return;
        };
        let header_hash = compute_seeded_header_hash(hf, tokens);
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert_seeded_jinja(SeededAdoptedJinjaEntry {
                seed_id: 0,
                cache_salt,
                header_hash,
                tokens: Arc::from(tokens),
                approx_bytes,
                inserted_gen: 0,
            });
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn turn_history_for_test(&self) -> &Arc<Mutex<TurnTokenHistory>> {
        &self.turn_history
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn seeded_jinja_len_for_test(&self) -> usize {
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .seeded_jinja_entries
            .len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn jinja_entries_len_for_test(&self) -> usize {
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .jinja_entries
            .len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_max_history_bytes_for_test(&self, max_bytes: Option<usize>) {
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn encode_prompt_with_history(
        &self,
        full_text: &str,
        cache_salt: Option<u64>,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        self.encode_prompt_with_history_inner(full_text, cache_salt)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn encode_prompt_with_history(
        &self,
        full_text: &str,
        cache_salt: Option<u64>,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        self.encode_prompt_with_history_inner(full_text, cache_salt)
    }

    fn encode_prompt_with_history_inner(
        &self,
        full_text: &str,
        cache_salt: Option<u64>,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        Self::clear_stashed_prompt_hash();
        let hf = match &self.tokenizer {
            super::TokenizerBackend::Hf(hf) => hf,
            super::TokenizerBackend::Tekken(tekken) => {
                return tekken.encode_with_offsets(full_text, false);
            }
        };
        let Some(salt) = cache_salt else {
            let encoding = Self::encode_internal(hf, full_text, Some(false))?;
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
            let byte_level_fast = is_context_free_byte_level_decoder(hf);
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
                                    && hf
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

                let score =
                    score_seed_prefix_bytes(hf, &seeded.tokens, full_text, skip_toks, start_byte);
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
                    #[cfg(any(test, feature = "test-hooks"))]
                    SEED_FULL_MATERIALIZATIONS.with(|c| c.set(c.get() + 1));
                    let Some((decoded_text, offsets, clean_split)) =
                        decode_generated_with_offsets(hf, 0, &seeded.tokens)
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
                            inserted_gen: 0,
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
            && let Some(spliced) = try_splice_jinja_entry(hf, full_text, &entry, lcp_bytes)?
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
        let encoding = Self::encode_internal(hf, full_text, Some(false))?;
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn pin_pending_prompt(
        &self,
        cache_salt: u64,
        logical_prompt_tokens: &[u32],
    ) -> Option<PendingPromptPin> {
        self.pin_pending_prompt_inner(cache_salt, logical_prompt_tokens)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn pin_pending_prompt(
        &self,
        cache_salt: u64,
        logical_prompt_tokens: &[u32],
    ) -> Option<PendingPromptPin> {
        self.pin_pending_prompt_inner(cache_salt, logical_prompt_tokens)
    }

    fn pin_pending_prompt_inner(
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
            let hf = self.tokenizer.as_hf()?;
            let (tail_text, tail_offsets, tail_clean) =
                decode_generated_with_offsets(hf, text.len(), &prompt_tokens[matched_len..])?;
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn register_and_pin_continuation_prompt(
        &self,
        cache_salt: u64,
        full_tokens: &[u32],
        cached_comparison_tokens: &[u32],
        suffix_text: &str,
        suffix_tokens: &[u32],
        continuation_comparison_tokens: &[u32],
    ) -> Option<PendingPromptPin> {
        self.register_and_pin_continuation_prompt_inner(
            cache_salt,
            full_tokens,
            cached_comparison_tokens,
            suffix_text,
            suffix_tokens,
            continuation_comparison_tokens,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn register_and_pin_continuation_prompt(
        &self,
        cache_salt: u64,
        full_tokens: &[u32],
        cached_comparison_tokens: &[u32],
        suffix_text: &str,
        suffix_tokens: &[u32],
        continuation_comparison_tokens: &[u32],
    ) -> Option<PendingPromptPin> {
        self.register_and_pin_continuation_prompt_inner(
            cache_salt,
            full_tokens,
            cached_comparison_tokens,
            suffix_text,
            suffix_tokens,
            continuation_comparison_tokens,
        )
    }

    fn register_and_pin_continuation_prompt_inner(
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
            let hf = self.tokenizer.as_hf()?;
            let decoded_suffix_enc = Self::encode_internal(hf, suffix_text, Some(false)).ok()?;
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

            let hf = self.tokenizer.as_hf()?;
            let Ok(cand_enc) = Self::encode_internal(hf, cand_text.as_str(), Some(false)) else {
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
    #[cfg(not(feature = "test-hooks"))]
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

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_turn_token_history(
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
    #[cfg(not(feature = "test-hooks"))]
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
        self.record_turn_token_history_with_pin_inner(
            cache_salt,
            logical_prompt_tokens,
            generated_tokens,
            pre_finalize_finish_reason,
            eos_id,
            extra_eos_ids,
            is_inkling2,
            pin,
        );
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_turn_token_history_with_pin(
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
        self.record_turn_token_history_with_pin_inner(
            cache_salt,
            logical_prompt_tokens,
            generated_tokens,
            pre_finalize_finish_reason,
            eos_id,
            extra_eos_ids,
            is_inkling2,
            pin,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_turn_token_history_with_pin_inner(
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

        if is_inkling2 || self.is_tekken() {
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
                    inserted_gen: 0,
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

        let Some(hf) = self.tokenizer.as_hf() else {
            return;
        };
        let Some((gen_text, gen_offsets, gen_clean)) =
            decode_generated_with_offsets(hf, pending.text.len(), generated_body)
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
        if normalizer_alters_prefix_join(hf, &full_text, pending.text.len()) {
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
            inserted_gen: 0,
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn match_inkling2_assistant_block(
        &self,
        cache_salt: u64,
        emitted_prefix: &[u32],
        payload: &str,
        need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>> {
        self.match_inkling2_assistant_block_inner(cache_salt, emitted_prefix, payload, need_offsets)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn match_inkling2_assistant_block(
        &self,
        cache_salt: u64,
        emitted_prefix: &[u32],
        payload: &str,
        need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>> {
        self.match_inkling2_assistant_block_inner(cache_salt, emitted_prefix, payload, need_offsets)
    }

    fn match_inkling2_assistant_block_inner(
        &self,
        cache_salt: u64,
        emitted_prefix: &[u32],
        payload: &str,
        need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>> {
        let Some(hf) = self.tokenizer.as_hf() else {
            return Ok(None);
        };
        if payload.is_empty() || hf.get_truncation().is_some() || hf.get_padding().is_some() {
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

        let added = hf.get_added_vocabulary().get_added_tokens_decoder();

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
            if hf
                .decode(cand, false)
                .is_ok_and(|decoded| decoded == payload)
            {
                let matched_len = cand.len();
                let offs = if need_offsets {
                    let (clean_splits, cand_offsets) =
                        match_inkling2_cand_prefix(hf, cand, payload, true);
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
                match_inkling2_cand_prefix(hf, cand, payload, need_offsets);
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
                if hf.get_normalizer().is_some() {
                    if norm_checks >= 8 {
                        break;
                    }
                    norm_checks += 1;
                    if normalizer_splits_segment(hf, payload, byte_len) {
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
            let suffix_enc = encode_literal_text_encoding(hf, suffix_text)?;
            let suffix_ids = suffix_enc.get_ids();

            // Guard against spurious Metaspace/SentencePiece leading space on the suffix.
            if let Some(&first_id) = suffix_ids.first()
                && !suffix_text.starts_with(' ')
                && !suffix_text.starts_with('\u{2581}')
                && (hf
                    .decode(&[first_id], false)
                    .is_ok_and(|s| s.starts_with(' '))
                    || hf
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

    /// Match an entire historical Mistral Tekken v15 assistant turn (`G_body`,
    /// excluding `</s>`) against recorded turns for `cache_salt` whose prefix
    /// equals `emitted_prefix`.
    ///
    /// Security & structural invariants:
    /// - Only returns verified tokens from recorded turns for `cache_salt`.
    /// - Strictly restricts every returned token to regular BPE tokens
    ///   (`>= num_special_tokens`) or the 4 assistant-body special tokens
    ///   (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`), never permitting
    ///   `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `[TOOL_RESULTS]`, `</s>`, etc.
    /// - Rejects unclosed `[THINK]` blocks at EOF so length-truncated turns
    ///   fall back cleanly to per-field span splicing inside `[THINK]...[/THINK]`.
    /// - Verifies structural equality via token-ID-exact `parse_mistral_tokens`
    ///   so whitespace trimming around `[THINK]`/visible text and JSON separator
    ///   differences in tool-call arguments still hit the exact recorded tokens.
    pub(crate) fn match_tekken_assistant_turn(
        &self,
        cache_salt: u64,
        emitted_prefix: &[u32],
        reasoning: Option<&str>,
        content: &str,
        tool_calls: &[super::ToolCall],
    ) -> Option<Vec<u32>> {
        let tekken = self.tokenizer.as_tekken()?;
        let candidates = self
            .turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .matching_inkling2_candidates(cache_salt, emitted_prefix);
        if candidates.is_empty() {
            return None;
        }

        let ids = tekken.special_ids();
        let expected_reasoning = reasoning.filter(|s| !s.is_empty());
        let mut best: Option<(usize, Arc<Inkling2TurnEntry>, Vec<u32>)> = None;

        for entry in candidates {
            let tail = &entry.tokens[emitted_prefix.len()..];
            let body_len = tail
                .iter()
                .take_while(|&&id| is_allowed_tekken_assistant_token(tekken, ids, id))
                .count();
            if body_len == 0 {
                continue;
            }
            if body_len < tail.len() && tail[body_len] != ids.eos {
                continue;
            }
            let cand = &tail[..body_len];
            if has_unclosed_think_at_eof(ids, cand) {
                continue;
            }

            let parsed = crate::tools::mistral::parse_mistral_tokens(tekken, cand);
            if parsed.thinking.as_deref() != expected_reasoning
                || parsed.text != content
                || parsed.tool_calls.len() != tool_calls.len()
            {
                continue;
            }
            let calls_match =
                parsed
                    .tool_calls
                    .iter()
                    .zip(tool_calls.iter())
                    .all(|(p_tc, m_tc)| {
                        p_tc.status == "ok"
                            && p_tc.name == m_tc.name
                            && tekken_tool_args_match(&p_tc.arguments, &m_tc.arguments)
                    });
            if !calls_match {
                continue;
            }

            if best.as_ref().is_none_or(|(b, _, _)| body_len >= *b) {
                best = Some((body_len, Arc::clone(&entry), cand.to_vec()));
            }
        }

        let (_, winner, tokens) = best?;
        self.turn_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .touch_inkling2_entry(&winner);
        Some(tokens)
    }

    /// Match a single non-special Tekken assistant payload span (`thinking`,
    /// visible `content`, tool `name`, or tool `args_json`) against recorded
    /// turns for `cache_salt` whose prefix equals `emitted_prefix`.
    ///
    /// Only regular non-special tokens (`!tekken.is_special_token_id(id)`) are
    /// ever taken from history, and any unmatched tail is encoded via
    /// `tekken.encode_ordinary` / `tekken.encode_with_offsets`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn match_tekken_assistant_span(
        &self,
        cache_salt: u64,
        emitted_prefix: &[u32],
        payload: &str,
        need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>> {
        let Some(tekken) = self.tokenizer.as_tekken() else {
            return Ok(None);
        };
        if payload.is_empty() {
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

        let vocab_size = tekken.vocab_size();
        let mut best: Option<(
            usize,
            Arc<Inkling2TurnEntry>,
            Vec<u32>,
            Option<Vec<(usize, usize)>>,
        )> = None;

        for entry in candidates {
            let tail = &entry.tokens[emitted_prefix.len()..];
            let non_special_len = tail
                .iter()
                .take_while(|&&id| (id as usize) < vocab_size && !tekken.is_special_token_id(id))
                .count();
            if non_special_len == 0 {
                continue;
            }
            let cand = &tail[..non_special_len];

            // Exact match (selection independent of `need_offsets`).
            if tekken
                .decode(cand, false)
                .is_ok_and(|decoded| decoded == payload)
            {
                let matched_len = cand.len();
                let offs = if need_offsets {
                    let (clean_splits, cand_offsets) =
                        match_tekken_cand_prefix(tekken, cand, payload, true);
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

            // Prefix match / partial-prefix rescue path.
            let (clean_splits, cand_offsets) =
                match_tekken_cand_prefix(tekken, cand, payload, need_offsets);
            let Some(&(last_tok_len, last_byte_len)) = clean_splits.last() else {
                continue;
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

            // Partial prefix splice: back off past any combining mark or ZWJ.
            let Some((matched_toks, split_byte)) =
                clean_splits.iter().rev().copied().find(|&(_, byte_len)| {
                    byte_len > 0
                        && byte_len < payload.len()
                        && payload.is_char_boundary(byte_len)
                        && !starts_with_combining_or_zwj(&payload[byte_len..])
                })
            else {
                continue;
            };

            let suffix_text = &payload[split_byte..];
            let (suffix_ids, suffix_offsets) = if need_offsets {
                let (ids, offs) = tekken.encode_with_offsets(suffix_text, false)?;
                (ids, Some(offs))
            } else {
                (tekken.encode_ordinary(suffix_text)?, None)
            };

            let mut spliced = Vec::with_capacity(matched_toks + suffix_ids.len());
            spliced.extend_from_slice(&cand[..matched_toks]);
            spliced.extend_from_slice(&suffix_ids);

            let offs = suffix_offsets.map(|s_offs| {
                let mut all_offsets = Vec::with_capacity(spliced.len());
                all_offsets.extend_from_slice(&cand_offsets[..matched_toks]);
                all_offsets.extend(s_offs.into_iter().map(|(s, e)| {
                    if s == 0 && e == 0 {
                        (0, 0)
                    } else {
                        (split_byte + s, split_byte + e)
                    }
                }));
                all_offsets
            });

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

/// Adapter binding a [`Qwen3Tokenizer`] and `cache_salt` to
/// [`super::tekken::TekkenTurnHistory`].
pub(crate) struct TekkenHistoryLookup<'a> {
    pub(crate) tokenizer: &'a Qwen3Tokenizer,
    pub(crate) cache_salt: u64,
}

impl super::tekken::TekkenTurnHistory for TekkenHistoryLookup<'_> {
    fn match_assistant_turn(
        &self,
        emitted_prefix: &[u32],
        reasoning: Option<&str>,
        content: &str,
        tool_calls: &[super::ToolCall],
    ) -> Option<Vec<u32>> {
        self.tokenizer.match_tekken_assistant_turn(
            self.cache_salt,
            emitted_prefix,
            reasoning,
            content,
            tool_calls,
        )
    }

    fn match_assistant_span(
        &self,
        emitted_prefix: &[u32],
        payload: &str,
        need_offsets: bool,
    ) -> Result<Option<(Vec<u32>, Option<Vec<(usize, usize)>>)>> {
        self.tokenizer.match_tekken_assistant_span(
            self.cache_salt,
            emitted_prefix,
            payload,
            need_offsets,
        )
    }
}

fn is_allowed_tekken_assistant_token(
    tekken: &super::tekken::TekkenTokenizer,
    ids: super::tekken::TekkenSpecialIds,
    id: u32,
) -> bool {
    if (id as usize) >= tekken.vocab_size() {
        return false;
    }
    if !tekken.is_special_token_id(id) {
        return true;
    }
    Some(id) == ids.begin_think
        || Some(id) == ids.end_think
        || Some(id) == ids.tool_calls
        || Some(id) == ids.args
}

fn has_unclosed_think_at_eof(ids: super::tekken::TekkenSpecialIds, cand: &[u32]) -> bool {
    let mut i = 0usize;
    while i < cand.len() {
        let tok = cand[i];
        if Some(tok) == ids.tool_calls {
            return false;
        }
        if Some(tok) == ids.begin_think {
            i += 1;
            while i < cand.len() && Some(cand[i]) == ids.begin_think {
                i += 1;
            }
            let mut depth = 1usize;
            let mut first_close: Option<usize> = None;
            let mut matched_close: Option<usize> = None;
            let mut terminated_by_tool: Option<usize> = None;
            let mut scan = i;
            while scan < cand.len() {
                let t = cand[scan];
                if Some(t) == ids.tool_calls {
                    terminated_by_tool = Some(scan);
                    break;
                }
                if Some(t) == ids.begin_think {
                    depth += 1;
                } else if Some(t) == ids.end_think {
                    if first_close.is_none() {
                        first_close = Some(scan);
                    }
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        matched_close = Some(scan);
                        break;
                    }
                }
                scan += 1;
            }
            if let Some(close_idx) = matched_close.or(first_close) {
                i = close_idx + 1;
            } else if let Some(tool_idx) = terminated_by_tool {
                i = tool_idx;
            } else {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

fn tekken_tool_args_match(parsed_val: &serde_json::Value, raw_replay_args: &str) -> bool {
    if raw_replay_args.is_empty() {
        return matches!(parsed_val, serde_json::Value::Object(m) if m.is_empty());
    }
    serde_json::from_str::<serde_json::Value>(raw_replay_args)
        .is_ok_and(|replay_val| replay_val == *parsed_val)
}

fn match_tekken_cand_prefix(
    tekken: &super::tekken::TekkenTokenizer,
    cand: &[u32],
    payload: &str,
    need_offsets: bool,
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let mut ds = tekken.decode_stream(false);
    let mut matched_bytes = 0usize;
    let mut clean_splits: Vec<(usize, usize)> = Vec::new();
    let mut offsets: Vec<(usize, usize)> = if need_offsets {
        Vec::with_capacity(cand.len())
    } else {
        Vec::new()
    };
    let mut pending_start: Option<usize> = None;

    for (idx, &tid) in cand.iter().enumerate() {
        let piece = ds.step(tid);
        if piece.is_empty() {
            if need_offsets {
                offsets.push((matched_bytes, matched_bytes));
            }
            if pending_start.is_none() {
                pending_start = Some(idx);
            }
            continue;
        }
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
        if !ds.has_pending_bytes() && !piece.ends_with('\u{FFFD}') {
            clean_splits.push((idx + 1, end));
        }
        if matched_bytes == payload.len() && !ds.has_pending_bytes() {
            break;
        }
    }

    (clean_splits, offsets)
}
