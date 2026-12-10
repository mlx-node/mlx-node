//! Content-keyed resume states for hybrid paged-KV + recurrent/sidecar turns
//! (Splash `StateCache`).
//!
//! An entry is one state on one complete KV block: the recurrent/sidecar cell
//! at a block-aligned row of a token lineage. It holds no target KV: the KV is
//! the prefix cache's chain, which the entry keeps resident by marking the
//! block it sits on (Splash `StateMarks`). Lookup keys on the paged
//! allocator's chained block hashes plus an exact token compare and the cache
//! salt; the owner id plays no part. Memory alone bounds the store: the
//! governor takes its entries as units (Splash has no count or byte cap).
//!
//! Every byte the store holds is an MLX array the allocator already counts, so
//! nothing here registers with `cache_limit::coordinator()`.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use mlx_paged_attn::CacheRecency;
use napi::bindgen_prelude::*;

use crate::transformer::cold_tier::part_page_image_keys;

/// Bytes a parked state keeps alive.
pub trait StateBytes {
    fn state_bytes(&self) -> u64;
}

/// The prompt or history a key is computed from. Blocks past the end of
/// `extra_keys` carry no extra keys.
#[derive(Clone, Copy)]
pub struct Lineage<'a> {
    pub tokens: &'a [u32],
    pub extra_keys: &'a [Vec<u64>],
    pub salt: u64,
}

impl<'a> Lineage<'a> {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn text(tokens: &'a [u32], salt: u64) -> Self {
        Self {
            tokens,
            extra_keys: &[],
            salt,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn text(tokens: &'a [u32], salt: u64) -> Self {
        Self {
            tokens,
            extra_keys: &[],
            salt,
        }
    }
}

pub type EntryId = u64;

/// The rows a state may hold past its last whole 32-token block: the 16-row
/// part page a state moved from a 16-token store ends on. Its KV is a
/// fragment object of that many rows on the tier, not a block.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const PART_PAGE_ROWS: usize = 16;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const PART_PAGE_ROWS: usize = 16;

/// A publication's class (Splash `StateClass` as `StateCache` keeps it): a
/// checkpoint is disposable and goes before ordinary states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateClass {
    Checkpoint,
    Ordinary,
}

/// What [`HybridStateStore::insert`] did: `new` is false when a state on the
/// same block was reused, `upgraded` when that reuse made a checkpoint
/// ordinary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inserted {
    pub id: EntryId,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) new: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub new: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) upgraded: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub upgraded: bool,
}

/// A state's copy on the SSD tier (Splash `StateCache::Entry::disk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskCopy {
    pub key: mlx_paged_attn::ColdCacheKey,
    /// The object's file size, what the tier's quota is charged.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) bytes: u64,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub bytes: u64,
    /// The write landed; until then the copy is in flight.
    pub landed: bool,
    /// The first row the copy's context window holds (Splash
    /// `QwenLogicalLengths`, which the entry keeps beside its slot).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) window_begin: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub window_begin: u32,
    /// Some block of the state's chain is not on the tier yet: the chain
    /// stays marked (Splash `StateCache::marks`: a disk state needs its KV
    /// as it is).
    pub chain_owed: bool,
}

#[cfg(feature = "test-hooks")]
impl DiskCopy {
    #[doc(hidden)]
    pub fn new(
        key: mlx_paged_attn::ColdCacheKey,
        bytes: u64,
        landed: bool,
        window_begin: u32,
        chain_owed: bool,
    ) -> Self {
        Self {
            key,
            bytes,
            landed,
            window_begin,
            chain_owed,
        }
    }
}

/// One state on one block: a RAM copy, a disk copy, or both (Splash
/// `StateCache::Entry`).
pub struct Entry<S> {
    id: EntryId,
    block_size: u32,
    salt: u64,
    tokens: Vec<u32>,
    /// Per whole block, from block 0; blocks past the end carry none.
    extra_keys: Vec<Vec<u64>>,
    chain: Vec<u64>,
    ram: Option<S>,
    /// Store generation stamped whenever `ram` is created, promoted, or replaced
    /// (`0` when `ram` is `None`). Enables incremental `States::prune()` when
    /// `prefix_cache_removal_epoch` has not advanced.
    ram_generation: u64,
    /// The state's own bytes, its lineage aside (Splash `cachedBytes`).
    cached_bytes: u64,
    lineage_bytes: u64,
    disk: Option<DiskCopy>,
    last_used: u64,
    checkpoint: bool,
    publication: u64,
}

impl<S> Entry<S> {
    pub fn id(&self) -> EntryId {
        self.id
    }

    /// The row the state resumes at: its lineage's length.
    pub fn depth(&self) -> usize {
        self.tokens.len()
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Its blocks' image keys, the last listed one carrying some.
    pub fn extra_keys(&self) -> &[Vec<u64>] {
        &self.extra_keys
    }

    /// Chain hashes of the entry's whole blocks.
    pub fn chain(&self) -> &[u64] {
        &self.chain
    }

    /// The block the state sits on (Splash keys a state by its KV block).
    pub fn mark(&self) -> u64 {
        self.chain.last().copied().unwrap_or_default()
    }

    /// The RAM copy; `None` for a state on disk only.
    pub fn ram(&self) -> Option<&S> {
        self.ram.as_ref()
    }

    /// Store generation when `ram` was last installed, promoted, or replaced
    /// (`0` when disk-only).
    pub(crate) fn ram_generation(&self) -> u64 {
        self.ram_generation
    }

    pub fn disk(&self) -> Option<&DiskCopy> {
        self.disk.as_ref()
    }

    pub fn salt(&self) -> u64 {
        self.salt
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn block_size(&self) -> u32 {
        self.block_size
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// The RAM copy's bytes and its lineage's token and chain vectors: a
    /// state on disk only holds its lineage alone.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn state_bytes(&self) -> u64 {
        self.state_bytes_inner()
    }

    /// The RAM copy's bytes and its lineage's token and chain vectors: a
    /// state on disk only holds its lineage alone.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn state_bytes(&self) -> u64 {
        self.state_bytes_inner()
    }

    fn state_bytes_inner(&self) -> u64 {
        let ram = if self.ram.is_some() {
            self.cached_bytes
        } else {
            0
        };
        ram.saturating_add(self.lineage_bytes)
    }

    /// Its block's chain must stay resident: a RAM copy, or a disk copy
    /// whose chain is not all on the tier yet.
    fn marks_chain(&self) -> bool {
        self.ram.is_some() || self.disk.is_some_and(|disk| disk.chain_owed)
    }

    pub fn last_used(&self) -> u64 {
        self.last_used
    }

    pub fn checkpoint(&self) -> bool {
        self.checkpoint
    }

    /// Set once when the entry is made; an upgrade keeps it (Splash
    /// `StateCache::entryFor`, `makeOrdinary`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn publication(&self) -> u64 {
        self.publication
    }

    /// Set once when the entry is made; an upgrade keeps it (Splash
    /// `StateCache::entryFor`, `makeOrdinary`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn publication(&self) -> u64 {
        self.publication
    }

    /// The bytes its RAM copy holds once it has one, its lineage's too.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.resident_bytes_inner()
    }

    /// The bytes its RAM copy holds once it has one, its lineage's too.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes_inner()
    }

    fn resident_bytes_inner(&self) -> u64 {
        self.cached_bytes.saturating_add(self.lineage_bytes)
    }

    /// O(1) structural and tip-hash prefilter for [`Self::resumes`].
    ///
    /// Every entry that can resume `prompt` passes this check; callers sort
    /// surviving candidates deepest-first and run [`Self::resumes_verify`]
    /// lazily so only strictly deepest matching candidates incur full chain
    /// and token slice comparisons.
    fn resumes_fast(&self, prompt: &PromptKey<'_>) -> bool {
        let depth = self.depth();
        let blocks = self.chain.len();
        if !(self.ram.is_some() || self.disk.is_some())
            || depth == 0
            || depth >= prompt.tokens.len()
            || self.block_size != prompt.block_size
            || self.salt != prompt.salt
        {
            return false;
        }
        // O(1) tip-hash check: if the entry has whole blocks, its tip hash must
        // match `prompt.chain[blocks - 1]`. Safe for empty chains (`blocks == 0`)
        // because `last()` is `None`.
        if let Some(&tip) = self.chain.last()
            && prompt.chain.get(blocks - 1) != Some(&tip)
        {
            return false;
        }
        if !depth.is_multiple_of(self.block_size as usize) {
            let on_part_page = blocks > 0
                && part_page_image_keys(keys_at(prompt.extra_keys, blocks), PART_PAGE_ROWS)
                    .is_some_and(|keys| keys == keys_at(&self.extra_keys, blocks));
            if !on_part_page {
                return false;
            }
        }
        true
    }

    /// Exact chain and token verification after [`Self::resumes_fast`].
    fn resumes_verify(&self, prompt: &PromptKey<'_>) -> bool {
        let depth = self.depth();
        let blocks = self.chain.len();
        prompt.chain.get(..blocks) == Some(&self.chain[..])
            && prompt.tokens[..depth] == self.tokens[..]
    }
}

/// The image keys of block `index`; none past the end of `keys`.
fn keys_at(keys: &[Vec<u64>], index: usize) -> &[u64] {
    keys.get(index).map_or(&[][..], Vec::as_slice)
}

struct PromptKey<'a> {
    tokens: &'a [u32],
    extra_keys: &'a [Vec<u64>],
    chain: &'a [u64],
    block_size: u32,
    salt: u64,
}

#[cfg(not(feature = "test-hooks"))]
fn block_chain(lineage: Lineage<'_>, block_size: u32) -> Vec<u64> {
    block_chain_inner(lineage, block_size)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn block_chain(lineage: Lineage<'_>, block_size: u32) -> Vec<u64> {
    block_chain_inner(lineage, block_size)
}

fn block_chain_inner(lineage: Lineage<'_>, block_size: u32) -> Vec<u64> {
    let bs = block_size as usize;
    if bs == 0 {
        return Vec::new();
    }
    let blocks = lineage.tokens.len() / bs;
    if blocks == 0 || u32::try_from(blocks * bs).is_err() {
        return Vec::new();
    }
    let whole_tokens = &lineage.tokens[..blocks * bs];
    if lineage.extra_keys.len() >= blocks {
        return mlx_paged_attn::chain_hashes_per_block(
            whole_tokens,
            block_size,
            &lineage.extra_keys[..blocks],
            lineage.salt,
        );
    }
    if lineage.extra_keys.is_empty() {
        return mlx_paged_attn::chain_hashes(whole_tokens, block_size, &[], lineage.salt);
    }
    let prefix_blocks = lineage.extra_keys.len();
    let mut hashes = mlx_paged_attn::chain_hashes_per_block(
        &whole_tokens[..prefix_blocks * bs],
        block_size,
        lineage.extra_keys,
        lineage.salt,
    );
    hashes.reserve(blocks - prefix_blocks);
    let mut parent = hashes.last().copied().unwrap_or(0);
    for block_tokens in whole_tokens[prefix_blocks * bs..].chunks_exact(bs) {
        let hash = mlx_paged_attn::hash_tokens(block_tokens, parent, &[]);
        hashes.push(hash);
        parent = hash;
    }
    hashes
}

/// The bytes an entry's lineage vectors hold.
pub fn lineage_bytes(tokens: usize, chain: usize) -> u64 {
    (tokens as u64)
        .saturating_mul(std::mem::size_of::<u32>() as u64)
        .saturating_add((chain as u64).saturating_mul(std::mem::size_of::<u64>() as u64))
}

/// Shared by every store, so a store built in another's place never
/// repeats a generation the old one handed out.
static GENERATIONS: AtomicU64 = AtomicU64::new(1);

fn next_generation() -> u64 {
    GENERATIONS.fetch_add(1, Ordering::Relaxed)
}

mod hit_types {
    use super::EntryId;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct StoreHit {
        pub id: EntryId,
        pub depth: usize,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use hit_types::StoreHit;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use hit_types::StoreHit;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreBytes {
    pub entries: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) state_bytes: u64,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub state_bytes: u64,
}

pub struct HybridStateStore<S> {
    block_size: u32,
    entries: Vec<Entry<S>>,
    next_id: EntryId,
    publications: u64,
    /// Blocks an unfinished turn resumes from, with an entry there or not
    /// (Splash `StateCache::uses_`).
    uses: HashMap<u64, u32>,
    recency: Arc<CacheRecency>,
    /// Taken anew whenever an entry, or its RAM or disk copy, comes or
    /// goes.
    generation: u64,
    /// Latest `generation` at which any entry gained or replaced a RAM copy
    /// (`push_entry` with `ram.is_some()`, `promote`, `replace_ram`).
    ram_generation: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    verify_calls: AtomicU64,
}

impl<S: StateBytes> HybridStateStore<S> {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new(block_size: u32) -> Self {
        Self::new_inner(block_size)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(block_size: u32) -> Self {
        Self::new_inner(block_size)
    }

    fn new_inner(block_size: u32) -> Self {
        Self {
            block_size: block_size.max(1),
            entries: Vec::new(),
            next_id: 1,
            publications: 0,
            uses: HashMap::new(),
            recency: Arc::new(CacheRecency::new()),
            generation: next_generation(),
            ram_generation: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            verify_calls: AtomicU64::new(0),
        }
    }

    /// Equal across two reads only when no entry and no copy of one came
    /// or went between them: a lookup's answer, and whether its entry has a
    /// copy, stand while it does.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Latest store generation at which any entry gained or replaced a RAM
    /// copy (`0` until the first RAM copy is added).
    pub(crate) fn ram_generation(&self) -> u64 {
        self.ram_generation
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn verify_calls_for_test(&self) -> u64 {
        self.verify_calls.load(Ordering::Relaxed)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn reset_verify_calls_for_test(&self) {
        self.verify_calls.store(0, Ordering::Relaxed);
    }

    fn verify_entry(&self, entry: &Entry<S>, key: &PromptKey<'_>) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        self.verify_calls.fetch_add(1, Ordering::Relaxed);
        entry.resumes_verify(key)
    }

    fn changed(&mut self) {
        self.generation = next_generation();
    }

    /// Bumps the store generation when external cache residency backing an
    /// existing entry changes (for example, re-registering a previously cold
    /// Global KV chain), ensuring cached prefix probes cannot stay stale.
    pub(crate) fn mark_changed(&mut self) {
        self.changed();
    }

    /// Stamp from `recency` from now on, the clock the model's other caches
    /// share.
    pub(crate) fn share_recency(&mut self, recency: Arc<CacheRecency>) {
        self.recency = recency;
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn block_size(&self) -> u32 {
        self.block_size
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn bytes(&self) -> StoreBytes {
        StoreBytes {
            entries: self.entries.len(),
            state_bytes: self
                .entries
                .iter()
                .fold(0, |sum, entry| sum.saturating_add(entry.state_bytes())),
        }
    }

    pub fn entries(&self) -> impl Iterator<Item = &Entry<S>> {
        self.entries.iter()
    }

    pub fn get(&self, id: EntryId) -> Option<&Entry<S>> {
        self.entries.iter().find(|entry| entry.id == id)
    }

    fn get_mut(&mut self, id: EntryId) -> Option<&mut Entry<S>> {
        self.entries.iter_mut().find(|entry| entry.id == id)
    }

    fn prompt_key_with_chain<'a>(&self, lineage: Lineage<'a>, chain: &'a [u64]) -> PromptKey<'a> {
        PromptKey {
            tokens: lineage.tokens,
            extra_keys: lineage.extra_keys,
            chain,
            block_size: self.block_size,
            salt: lineage.salt,
        }
    }

    /// Compute the chained block hashes for `prompt`'s whole blocks, as the
    /// store keys them. Callers can reuse the returned chain across
    /// [`Self::deepest_accepted_within_with_chain`] and paged prefix lookups.
    pub fn compute_chain(&self, prompt: Lineage<'_>) -> Vec<u64> {
        block_chain(prompt, self.block_size)
    }

    /// Publishes `state` at the end of `lineage`, which must be a whole
    /// number of blocks (Splash `Cache::blockAt`). A state already on the
    /// same block of the same lineage is reused and restamped instead, an
    /// ordinary publication upgrading a checkpoint there (Splash
    /// `reuseCompositeState`: one state per block). A checkpoint at a block
    /// in use is ordinary at once (Splash `StateCache::publicationEntry`).
    pub fn insert(
        &mut self,
        lineage: Lineage<'_>,
        state: S,
        class: StateClass,
    ) -> Result<Inserted> {
        let row = lineage.tokens.len();
        let bs = self.block_size as usize;
        if row == 0 || !row.is_multiple_of(bs) {
            return Err(Error::from_reason(format!(
                "DFlash2 state at row {row} is not a complete KV block (block size {bs})"
            )));
        }
        let chain = block_chain(lineage, self.block_size);
        let key = self.prompt_key_with_chain(lineage, &chain);
        if let Some(id) = self.entry_on(&key) {
            let upgraded = class == StateClass::Ordinary && self.make_ordinary(id);
            self.restamp(id);
            return Ok(Inserted {
                id,
                new: false,
                upgraded,
            });
        }
        let cached_bytes = state.state_bytes();
        Ok(self.push_entry(lineage, chain, Some(state), cached_bytes, class, None))
    }

    /// Like [`Self::insert`], reusing a precomputed block hash `chain` so
    /// incremental callers (such as rolling decode checkpoints) avoid
    /// re-hashing the full prefix on every block crossing.
    pub(crate) fn insert_with_chain(
        &mut self,
        lineage: Lineage<'_>,
        chain: Vec<u64>,
        state: S,
        class: StateClass,
    ) -> Result<Inserted> {
        let row = lineage.tokens.len();
        let bs = self.block_size as usize;
        if row == 0 || !row.is_multiple_of(bs) {
            return Err(Error::from_reason(format!(
                "DFlash2 state at row {row} is not a complete KV block (block size {bs})"
            )));
        }
        let blocks = row / bs;
        if chain.len() != blocks {
            return Err(Error::from_reason(format!(
                "DFlash2 state chain length {} does not match {blocks} blocks at row {row}",
                chain.len()
            )));
        }
        debug_assert_eq!(
            chain,
            block_chain(lineage, self.block_size),
            "precomputed block chain must match HybridStateStore::block_chain"
        );
        let key = self.prompt_key_with_chain(lineage, &chain);
        if let Some(id) = self.entry_on(&key) {
            let upgraded = class == StateClass::Ordinary && self.make_ordinary(id);
            self.restamp(id);
            return Ok(Inserted {
                id,
                new: false,
                upgraded,
            });
        }
        let cached_bytes = state.state_bytes();
        Ok(self.push_entry(lineage, chain, Some(state), cached_bytes, class, None))
    }

    /// Publishes a state whose only copy is `disk`, `cached_bytes` long,
    /// at the end of `lineage` (Splash `StateCache::publishStateToDisk`: a
    /// block's state is published once, so no state may sit there).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn insert_disk(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
    ) -> Result<EntryId> {
        self.insert_disk_inner(lineage, cached_bytes, class, disk)
    }

    /// Publishes a state whose only copy is `disk`, `cached_bytes` long,
    /// at the end of `lineage` (Splash `StateCache::publishStateToDisk`: a
    /// block's state is published once, so no state may sit there).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn insert_disk(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
    ) -> Result<EntryId> {
        self.insert_disk_inner(lineage, cached_bytes, class, disk)
    }

    fn insert_disk_inner(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
    ) -> Result<EntryId> {
        let row = lineage.tokens.len();
        if row == 0 || !row.is_multiple_of(self.block_size as usize) {
            return Err(Error::from_reason(format!(
                "DFlash2 state at row {row} is not a complete KV block"
            )));
        }
        let chain = block_chain(lineage, self.block_size);
        let key = self.prompt_key_with_chain(lineage, &chain);
        if self.entry_on(&key).is_some() {
            return Err(Error::from_reason(
                "a block's state is published once; reuse it instead",
            ));
        }
        Ok(self
            .push_entry(lineage, chain, None, cached_bytes, class, Some(disk))
            .id)
    }

    /// Takes back a persistent tier's state whose only copy is `disk`,
    /// stamped `last_used` as its earlier process left it (Splash
    /// `StateCache::adoptDisk`: one state per block).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn adopt_disk(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
        last_used: u64,
    ) -> Result<EntryId> {
        self.adopt_disk_inner(lineage, cached_bytes, class, disk, last_used)
    }

    /// Takes back a persistent tier's state whose only copy is `disk`,
    /// stamped `last_used` as its earlier process left it (Splash
    /// `StateCache::adoptDisk`: one state per block).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn adopt_disk(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
        last_used: u64,
    ) -> Result<EntryId> {
        self.adopt_disk_inner(lineage, cached_bytes, class, disk, last_used)
    }

    fn adopt_disk_inner(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
        last_used: u64,
    ) -> Result<EntryId> {
        let id = self.insert_disk(lineage, cached_bytes, class, disk)?;
        if let Some(entry) = self.get_mut(id) {
            entry.last_used = last_used;
        }
        Ok(id)
    }

    /// [`Self::adopt_disk`] for a state on a part page: its lineage is whole
    /// 32-token blocks and [`PART_PAGE_ROWS`] more rows. Its chain is the
    /// whole blocks'; it keeps the image keys of its part page too, which
    /// its object's key and label carry.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn adopt_disk_on_part_page(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
        last_used: u64,
    ) -> Result<EntryId> {
        self.adopt_disk_on_part_page_inner(lineage, cached_bytes, class, disk, last_used)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn adopt_disk_on_part_page(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
        last_used: u64,
    ) -> Result<EntryId> {
        self.adopt_disk_on_part_page_inner(lineage, cached_bytes, class, disk, last_used)
    }

    fn adopt_disk_on_part_page_inner(
        &mut self,
        lineage: Lineage<'_>,
        cached_bytes: u64,
        class: StateClass,
        disk: DiskCopy,
        last_used: u64,
    ) -> Result<EntryId> {
        let row = lineage.tokens.len();
        let block = self.block_size as usize;
        if block != 2 * PART_PAGE_ROWS || row % block != PART_PAGE_ROWS {
            return Err(Error::from_reason(format!(
                "DFlash2 state at row {row} is not on a {PART_PAGE_ROWS}-row part page of \
                 {block}-token blocks"
            )));
        }
        let chain = block_chain(lineage, self.block_size);
        let key = self.prompt_key_with_chain(lineage, &chain);
        if self.entry_on(&key).is_some() {
            return Err(Error::from_reason(
                "a block's state is published once; reuse it instead",
            ));
        }
        let id = self
            .push_entry(lineage, chain, None, cached_bytes, class, Some(disk))
            .id;
        if let Some(entry) = self.get_mut(id) {
            entry.last_used = last_used;
        }
        Ok(id)
    }

    /// New stamps continue after `stamp`, one an earlier process handed out
    /// (Splash `CacheRecency::continueAfter`).
    pub(crate) fn continue_after(&self, stamp: u64) {
        self.recency.continue_after(stamp);
    }

    /// The clock's next stamp.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn next_stamp(&self) -> u64 {
        self.recency.next()
    }

    fn push_entry(
        &mut self,
        lineage: Lineage<'_>,
        chain: Vec<u64>,
        ram: Option<S>,
        cached_bytes: u64,
        class: StateClass,
        disk: Option<DiskCopy>,
    ) -> Inserted {
        let mark = chain.last().copied().unwrap_or_default();
        let checkpoint = class == StateClass::Checkpoint && !self.in_use(mark);
        let lineage_bytes = lineage_bytes(lineage.tokens.len(), chain.len());
        let part_page = usize::from(
            !lineage
                .tokens
                .len()
                .is_multiple_of(self.block_size as usize),
        );
        let mut extra_keys: Vec<Vec<u64>> = lineage
            .extra_keys
            .iter()
            .take(chain.len() + part_page)
            .cloned()
            .collect();
        while extra_keys.last().is_some_and(Vec::is_empty) {
            extra_keys.pop();
        }
        let id = self.next_id;
        self.next_id += 1;
        self.publications += 1;
        self.changed();
        let ram_generation = if ram.is_some() {
            self.ram_generation = self.generation;
            self.generation
        } else {
            0
        };
        let stamp = self.recency.next();
        self.entries.push(Entry {
            id,
            block_size: self.block_size,
            salt: lineage.salt,
            tokens: lineage.tokens.to_vec(),
            extra_keys,
            chain,
            ram,
            ram_generation,
            cached_bytes,
            lineage_bytes,
            disk,
            last_used: stamp,
            checkpoint,
            publication: self.publications,
        });
        Inserted {
            id,
            new: true,
            upgraded: false,
        }
    }

    /// Splash `Cache::superseded`: the ordinary states past `id`'s block
    /// all go on through one next block, so its conversation went on from
    /// it.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn superseded(&self, id: EntryId) -> bool {
        self.superseded_inner(id)
    }

    /// Splash `Cache::superseded`: the ordinary states past `id`'s block
    /// all go on through one next block, so its conversation went on from
    /// it.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn superseded(&self, id: EntryId) -> bool {
        self.superseded_inner(id)
    }

    fn superseded_inner(&self, id: EntryId) -> bool {
        let Some(entry) = self.get(id) else {
            return false;
        };
        let depth = entry.chain.len();
        let mut next: Option<u64> = None;
        for other in &self.entries {
            if other.checkpoint
                || other.chain.len() <= depth
                || other.chain[..depth] != entry.chain[..]
            {
                continue;
            }
            match next {
                Some(block) if block != other.chain[depth] => return false,
                _ => next = Some(other.chain[depth]),
            }
        }
        next.is_some()
    }

    /// The entry on `key`'s rows. No chain hash covers a part page's image
    /// keys, so a part-page key also needs that page's keys equal.
    fn entry_on(&self, key: &PromptKey<'_>) -> Option<EntryId> {
        let blocks = key.chain.len();
        let part_page = !key.tokens.len().is_multiple_of(key.block_size as usize);
        let tip = key.chain.last();
        self.entries
            .iter()
            .find(|old| {
                old.salt == key.salt
                    && old.block_size == key.block_size
                    && old.chain.len() == blocks
                    && old.chain.last() == tip
                    && old.tokens.len() == key.tokens.len()
                    && old.chain.as_slice() == key.chain
                    && old.tokens[..] == key.tokens[..]
                    && (!part_page
                        || keys_at(&old.extra_keys, blocks) == keys_at(key.extra_keys, blocks))
            })
            .map(Entry::id)
    }

    /// The block `lineage` ends on and the state there, if any (Splash
    /// `Cache::blockAt`, `StateCache::stateResident`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn locate(&self, lineage: Lineage<'_>) -> (u64, Option<EntryId>) {
        self.locate_inner(lineage)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn locate(&self, lineage: Lineage<'_>) -> (u64, Option<EntryId>) {
        self.locate_inner(lineage)
    }

    fn locate_inner(&self, lineage: Lineage<'_>) -> (u64, Option<EntryId>) {
        let chain = block_chain(lineage, self.block_size);
        let key = self.prompt_key_with_chain(lineage, &chain);
        (
            chain.last().copied().unwrap_or_default(),
            self.entry_on(&key),
        )
    }

    /// Like [`Self::locate`], reusing a precomputed block hash `chain` for
    /// whole-block lineages without re-hashing the prefix.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn locate_with_chain(
        &self,
        lineage: Lineage<'_>,
        chain: &[u64],
    ) -> (u64, Option<EntryId>) {
        self.locate_with_chain_inner(lineage, chain)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn locate_with_chain(&self, lineage: Lineage<'_>, chain: &[u64]) -> (u64, Option<EntryId>) {
        self.locate_with_chain_inner(lineage, chain)
    }

    fn locate_with_chain_inner(
        &self,
        lineage: Lineage<'_>,
        chain: &[u64],
    ) -> (u64, Option<EntryId>) {
        let mark = chain.last().copied().unwrap_or_default();
        let found = self
            .entries
            .iter()
            .find(|old| {
                old.mark() == mark
                    && old.salt == lineage.salt
                    && old.block_size == self.block_size
                    && old.chain.as_slice() == chain
                    && old.tokens[..] == lineage.tokens[..]
            })
            .map(Entry::id);
        (mark, found)
    }

    /// Reuses entry `id` and restamps it; an ordinary reuse upgrades a
    /// checkpoint, a checkpoint never downgrades an ordinary state (Splash
    /// `StateCache::reuseStoredState`). False when it is gone.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reuse(&mut self, id: EntryId, checkpoint: bool) -> bool {
        self.reuse_inner(id, checkpoint)
    }

    /// Reuses entry `id` and restamps it; an ordinary reuse upgrades a
    /// checkpoint, a checkpoint never downgrades an ordinary state (Splash
    /// `StateCache::reuseStoredState`). False when it is gone.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reuse(&mut self, id: EntryId, checkpoint: bool) -> bool {
        self.reuse_inner(id, checkpoint)
    }

    fn reuse_inner(&mut self, id: EntryId, checkpoint: bool) -> bool {
        if self.get(id).is_none() {
            return false;
        }
        if !checkpoint {
            self.make_ordinary(id);
        }
        self.restamp(id);
        true
    }

    /// True when `id` was a checkpoint (Splash `StateCache::makeOrdinary`:
    /// the publication stays).
    fn make_ordinary(&mut self, id: EntryId) -> bool {
        self.get_mut(id)
            .is_some_and(|entry| std::mem::replace(&mut entry.checkpoint, false))
    }

    fn restamp(&mut self, id: EntryId) {
        let stamp = self.recency.next();
        if let Some(entry) = self.get_mut(id) {
            entry.last_used = stamp;
        }
    }

    /// The deepest state `b < |P|` whose lineage equals `P[..b]`; on a tie
    /// the most recently used (Splash `StateCache::acquireDeepest`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn lookup(&self, prompt: Lineage<'_>) -> Option<StoreHit> {
        self.lookup_inner(prompt)
    }

    /// The deepest state `b < |P|` whose lineage equals `P[..b]`; on a tie
    /// the most recently used (Splash `StateCache::acquireDeepest`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn lookup(&self, prompt: Lineage<'_>) -> Option<StoreHit> {
        self.lookup_inner(prompt)
    }

    fn lookup_inner(&self, prompt: Lineage<'_>) -> Option<StoreHit> {
        self.lookup_within_inner(prompt, usize::MAX)
    }

    /// [`Self::lookup`] among states at most `depth` deep: the GDN half of a
    /// composite state serves a request that needs no draft (Splash
    /// `QwenStateStorage::restore` with `restoreDraftState` false).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn lookup_within(&self, prompt: Lineage<'_>, depth: usize) -> Option<StoreHit> {
        self.lookup_within_inner(prompt, depth)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn lookup_within(&self, prompt: Lineage<'_>, depth: usize) -> Option<StoreHit> {
        self.lookup_within_inner(prompt, depth)
    }

    fn lookup_within_inner(&self, prompt: Lineage<'_>, depth: usize) -> Option<StoreHit> {
        let chain = block_chain(prompt, self.block_size);
        let key = self.prompt_key_with_chain(prompt, &chain);
        let mut candidates: Vec<&Entry<S>> = self
            .entries
            .iter()
            .filter(|entry| entry.depth() <= depth && entry.resumes_fast(&key))
            .collect();
        candidates.sort_by_key(|entry| std::cmp::Reverse((entry.depth(), entry.last_used)));
        candidates
            .into_iter()
            .find(|entry| self.verify_entry(entry, &key))
            .map(|entry| StoreHit {
                id: entry.id,
                depth: entry.depth(),
            })
    }

    /// The deepest state of [`Self::lookup_within`] that `accept` takes,
    /// deeper ones it refuses passed over, the prompt's chain hashed once.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn deepest_accepted_within(
        &self,
        prompt: Lineage<'_>,
        depth: usize,
        accept: impl FnMut(EntryId) -> bool,
    ) -> Option<StoreHit> {
        let chain = self.compute_chain(prompt);
        self.deepest_accepted_within_with_chain(prompt, &chain, depth, accept)
    }

    /// The deepest state of [`Self::lookup_within`] that `accept` takes,
    /// deeper ones it refuses passed over, the prompt's chain hashed once.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn deepest_accepted_within(
        &self,
        prompt: Lineage<'_>,
        depth: usize,
        accept: impl FnMut(EntryId) -> bool,
    ) -> Option<StoreHit> {
        let chain = self.compute_chain(prompt);
        self.deepest_accepted_within_with_chain(prompt, &chain, depth, accept)
    }

    /// Like [`Self::deepest_accepted_within`], reusing a precomputed block hash
    /// `chain` (from [`Self::compute_chain`]) so callers do not re-hash the
    /// prompt across repeated probes or lookups.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn deepest_accepted_within_with_chain(
        &self,
        prompt: Lineage<'_>,
        chain: &[u64],
        depth: usize,
        accept: impl FnMut(EntryId) -> bool,
    ) -> Option<StoreHit> {
        self.deepest_accepted_within_with_chain_inner(prompt, chain, depth, accept)
    }

    /// Like [`Self::deepest_accepted_within`], reusing a precomputed block hash
    /// `chain` (from [`Self::compute_chain`]) so callers do not re-hash the
    /// prompt across repeated probes or lookups.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn deepest_accepted_within_with_chain(
        &self,
        prompt: Lineage<'_>,
        chain: &[u64],
        depth: usize,
        accept: impl FnMut(EntryId) -> bool,
    ) -> Option<StoreHit> {
        self.deepest_accepted_within_with_chain_inner(prompt, chain, depth, accept)
    }

    fn deepest_accepted_within_with_chain_inner(
        &self,
        prompt: Lineage<'_>,
        chain: &[u64],
        depth: usize,
        mut accept: impl FnMut(EntryId) -> bool,
    ) -> Option<StoreHit> {
        #[cfg(debug_assertions)]
        {
            let expected = block_chain(prompt, self.block_size);
            debug_assert!(
                chain.get(..expected.len()) == Some(expected.as_slice()),
                "precomputed block chain must match HybridStateStore::compute_chain"
            );
        }
        let key = self.prompt_key_with_chain(prompt, chain);
        let mut candidates: Vec<&Entry<S>> = self
            .entries
            .iter()
            .filter(|entry| entry.depth() <= depth && entry.resumes_fast(&key))
            .collect();
        candidates.sort_by_key(|entry| std::cmp::Reverse((entry.depth(), entry.last_used)));
        candidates
            .into_iter()
            .find(|entry| self.verify_entry(entry, &key) && accept(entry.id))
            .map(|entry| StoreHit {
                id: entry.id,
                depth: entry.depth(),
            })
    }

    /// All matching states strictly deeper than `floor` that satisfy `prefilter`,
    /// ordered deepest-first (breaking ties by `last_used`). Runs `prefilter` and
    /// the O(1) tip-hash check BEFORE sorting and full token verification so
    /// non-matching entries (such as RAM entries when scanning for disk-only
    /// states above `floor`) never incur full slice comparisons.
    pub(crate) fn collect_matching_above_with_chain(
        &self,
        prompt: Lineage<'_>,
        chain: &[u64],
        floor: usize,
        mut prefilter: impl FnMut(&Entry<S>) -> bool,
    ) -> Vec<StoreHit> {
        #[cfg(debug_assertions)]
        {
            let expected = block_chain(prompt, self.block_size);
            debug_assert!(
                chain.get(..expected.len()) == Some(expected.as_slice()),
                "precomputed block chain must match HybridStateStore::compute_chain"
            );
        }
        let key = self.prompt_key_with_chain(prompt, chain);
        let mut candidates: Vec<&Entry<S>> = self
            .entries
            .iter()
            .filter(|entry| entry.depth() > floor && prefilter(entry) && entry.resumes_fast(&key))
            .collect();
        if candidates.is_empty() {
            return Vec::new();
        }
        candidates.sort_by_key(|entry| std::cmp::Reverse((entry.depth(), entry.last_used)));
        candidates
            .into_iter()
            .filter(|entry| self.verify_entry(entry, &key))
            .map(|entry| StoreHit {
                id: entry.id,
                depth: entry.depth(),
            })
            .collect()
    }

    /// Stamps `id` newest (Splash `StateCache::release` after a restore).
    pub fn touch(&mut self, id: EntryId) {
        self.restamp(id);
    }

    /// An unfinished turn resumes from the state at `block`, published or
    /// yet to be; a checkpoint there becomes ordinary (Splash
    /// `StateCache::useState`). Recency is set when the last use ends.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn use_state(&mut self, block: u64) {
        self.use_state_inner(block);
    }

    /// An unfinished turn resumes from the state at `block`, published or
    /// yet to be; a checkpoint there becomes ordinary (Splash
    /// `StateCache::useState`). Recency is set when the last use ends.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn use_state(&mut self, block: u64) {
        self.use_state_inner(block);
    }

    fn use_state_inner(&mut self, block: u64) {
        let uses = self.uses.entry(block).or_insert(0);
        *uses += 1;
        if *uses == 1 {
            for entry in self
                .entries
                .iter_mut()
                .filter(|entry| entry.mark() == block)
            {
                entry.checkpoint = false;
            }
        }
    }

    /// Ends one use of `block`; at the last, its state becomes the newest of
    /// its class (Splash `StateCache::unuse`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn end_use(&mut self, block: u64) {
        self.end_use_inner(block);
    }

    /// Ends one use of `block`; at the last, its state becomes the newest of
    /// its class (Splash `StateCache::unuse`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn end_use(&mut self, block: u64) {
        self.end_use_inner(block);
    }

    fn end_use_inner(&mut self, block: u64) {
        let Some(uses) = self.uses.get_mut(&block) else {
            return;
        };
        *uses -= 1;
        if *uses > 0 {
            return;
        }
        self.uses.remove(&block);
        if let Some(id) = self
            .entries
            .iter()
            .find(|entry| entry.mark() == block)
            .map(Entry::id)
        {
            self.restamp(id);
        }
    }

    pub fn in_use(&self, block: u64) -> bool {
        self.uses.contains_key(&block)
    }

    /// `id` and its publication while it is a checkpoint (Splash
    /// `StateCache::checkpointState`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn checkpoint_state(&self, id: EntryId) -> Option<(EntryId, u64)> {
        self.checkpoint_state_inner(id)
    }

    /// `id` and its publication while it is a checkpoint (Splash
    /// `StateCache::checkpointState`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn checkpoint_state(&self, id: EntryId) -> Option<(EntryId, u64)> {
        self.checkpoint_state_inner(id)
    }

    fn checkpoint_state_inner(&self, id: EntryId) -> Option<(EntryId, u64)> {
        self.get(id)
            .filter(|entry| entry.checkpoint)
            .map(|entry| (entry.id, entry.publication))
    }

    /// Splash `StateCache::checkpointPinned`: no restore holds a lease on a
    /// stored state, so a checkpoint is never pinned.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn checkpoint_pinned(&self, _id: EntryId, _publication: u64) -> bool {
        false
    }

    /// Splash `StateCache::checkpointPinned`: no restore holds a lease on a
    /// stored state, so a checkpoint is never pinned.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn checkpoint_pinned(&self, _id: EntryId, _publication: u64) -> bool {
        false
    }

    /// Some entry sits on a strict descendant of `block` (Splash
    /// `KvCache::stateBelow`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn state_below(&self, block: u64) -> bool {
        self.state_below_inner(block)
    }

    /// Some entry sits on a strict descendant of `block` (Splash
    /// `KvCache::stateBelow`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn state_below(&self, block: u64) -> bool {
        self.state_below_inner(block)
    }

    fn state_below_inner(&self, block: u64) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.chain[..entry.chain.len().saturating_sub(1)].contains(&block))
    }

    /// The block hashes of `lineage`'s whole blocks, as the store keys them.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn chain(&self, lineage: Lineage<'_>) -> Vec<u64> {
        block_chain(lineage, self.block_size)
    }

    /// The block hashes of `lineage`'s whole blocks, as the store keys them.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn chain(&self, lineage: Lineage<'_>) -> Vec<u64> {
        block_chain(lineage, self.block_size)
    }

    /// Drops one entry; frees no block (its chain becomes dead leaves once
    /// the caller re-syncs the marks, Splash `StateCache::erase`). A use of
    /// its block stays.
    pub fn remove(&mut self, id: EntryId) -> bool {
        let before = self.entries.len();
        self.entries.retain(|entry| entry.id != id);
        let removed = self.entries.len() < before;
        if removed {
            self.changed();
        }
        removed
    }

    /// The block of every entry whose chain must stay resident.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn marks(&self) -> impl Iterator<Item = u64> + '_ {
        self.marks_inner()
    }

    /// The block of every entry whose chain must stay resident.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn marks(&self) -> impl Iterator<Item = u64> + '_ {
        self.marks_inner()
    }

    fn marks_inner(&self) -> impl Iterator<Item = u64> + '_ {
        self.entries
            .iter()
            .filter(|entry| entry.marks_chain())
            .map(Entry::mark)
    }

    /// Sets `id`'s disk copy; false when it is gone.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_disk(&mut self, id: EntryId, disk: Option<DiskCopy>) -> bool {
        self.set_disk_inner(id, disk)
    }

    /// Sets `id`'s disk copy; false when it is gone.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_disk(&mut self, id: EntryId, disk: Option<DiskCopy>) -> bool {
        self.set_disk_inner(id, disk)
    }

    fn set_disk_inner(&mut self, id: EntryId, disk: Option<DiskCopy>) -> bool {
        let set = self.get_mut(id).map(|entry| entry.disk = disk).is_some();
        if set {
            self.changed();
        }
        set
    }

    /// A copy taken here may land: the generation moves.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn disk_mut(&mut self, id: EntryId) -> Option<&mut DiskCopy> {
        self.disk_mut_inner(id)
    }

    /// A copy taken here may land: the generation moves.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disk_mut(&mut self, id: EntryId) -> Option<&mut DiskCopy> {
        self.disk_mut_inner(id)
    }

    fn disk_mut_inner(&mut self, id: EntryId) -> Option<&mut DiskCopy> {
        self.changed();
        self.get_mut(id).and_then(|entry| entry.disk.as_mut())
    }

    /// Gives disk-only `id` its RAM copy back (Splash
    /// `StateCache::promote`); false when it is gone or holds one.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn promote(&mut self, id: EntryId, state: S) -> bool {
        self.promote_inner(id, state)
    }

    /// Gives disk-only `id` its RAM copy back (Splash
    /// `StateCache::promote`); false when it is gone or holds one.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn promote(&mut self, id: EntryId, state: S) -> bool {
        self.promote_inner(id, state)
    }

    fn promote_inner(&mut self, id: EntryId, state: S) -> bool {
        let Some(pos) = self
            .entries
            .iter()
            .position(|entry| entry.id == id && entry.ram.is_none())
        else {
            return false;
        };
        self.changed();
        self.ram_generation = self.generation;
        let entry = &mut self.entries[pos];
        entry.cached_bytes = state.state_bytes();
        entry.ram = Some(state);
        entry.ram_generation = self.generation;
        true
    }

    /// Installs or replaces `id`'s RAM copy and updates `cached_bytes`
    /// atomically; false when `id` is gone.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn replace_ram(&mut self, id: EntryId, state: S) -> bool {
        self.replace_ram_inner(id, state)
    }

    /// Installs or replaces `id`'s RAM copy and updates `cached_bytes`
    /// atomically; false when `id` is gone.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn replace_ram(&mut self, id: EntryId, state: S) -> bool {
        self.replace_ram_inner(id, state)
    }

    fn replace_ram_inner(&mut self, id: EntryId, state: S) -> bool {
        let Some(pos) = self.entries.iter().position(|entry| entry.id == id) else {
            return false;
        };
        self.changed();
        self.ram_generation = self.generation;
        let entry = &mut self.entries[pos];
        entry.cached_bytes = state.state_bytes();
        entry.ram = Some(state);
        entry.ram_generation = self.generation;
        true
    }

    /// Mutates `id`'s resident RAM copy in place without replacing its payload
    /// or changing `cached_bytes`; `None` when `id` is gone or disk-only.
    pub(crate) fn ram_mut(&mut self, id: EntryId) -> Option<&mut S> {
        self.get_mut(id).and_then(|entry| entry.ram.as_mut())
    }

    /// Drops `id`'s RAM copy (Splash `StateCache::discardRam`).
    pub fn drop_ram(&mut self, id: EntryId) -> Option<S> {
        let dropped = self.get_mut(id).and_then(|entry| {
            let taken = entry.ram.take();
            if taken.is_some() {
                entry.ram_generation = 0;
            }
            taken
        });
        if dropped.is_some() {
            self.changed();
        }
        dropped
    }

    /// Drops every entry and use (`ResetScope::Command`, a new pool).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.uses.clear();
        self.changed();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_entry_chain_for_test(&mut self, index: usize, chain: Vec<u64>) {
        if let Some(entry) = self.entries.get_mut(index) {
            entry.chain = chain;
            let has_ram = entry.ram.is_some();
            self.changed();
            if has_ram {
                self.ram_generation = self.generation;
                self.entries[index].ram_generation = self.generation;
            }
        }
    }
}
