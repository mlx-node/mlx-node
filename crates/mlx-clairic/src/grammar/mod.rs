//! Pure-Rust constrained decoding engine backed by `llguidance` + `toktrie`
//! and a direct byte-level suffix-automaton masker for grounded text.

pub mod ebnf_to_lark;
pub mod suffix_masker;
pub mod tok_env;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use llguidance::api::{ParserLimits, TopLevelGrammar};
use llguidance::{Matcher, ParserFactory};
use mlx_tokenizer::Tokenizer;
use sha2::{Digest, Sha256};
use toktrie::{SimpleVob, TokEnv};

use crate::errors::{ClairicError, Result};
use ebnf_to_lark::clairic_ebnf_to_lark;
use suffix_masker::{SuffixAutomatonMasker, SuffixDfa};
use tok_env::build_tok_env;

/// Default maximum number of compiled grammar prototypes cached per [`GrammarEngine`].
const DEFAULT_GRAMMAR_CACHE_CAPACITY: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ParserLimitsKey {
    max_items_in_row: usize,
    initial_lexer_fuel: u64,
    step_lexer_fuel: u64,
    step_max_items: usize,
    max_lexer_states: usize,
    max_grammar_size: usize,
    precompute_large_lexemes: bool,
    verbose_errors: bool,
}

impl From<&ParserLimits> for ParserLimitsKey {
    fn from(limits: &ParserLimits) -> Self {
        Self {
            max_items_in_row: limits.max_items_in_row,
            initial_lexer_fuel: limits.initial_lexer_fuel,
            step_lexer_fuel: limits.step_lexer_fuel,
            step_max_items: limits.step_max_items,
            max_lexer_states: limits.max_lexer_states,
            max_grammar_size: limits.max_grammar_size,
            precompute_large_lexemes: limits.precompute_large_lexemes,
            verbose_errors: limits.verbose_errors,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum GrammarCacheKey {
    JsonSchema {
        canonical_json: String,
        limits: ParserLimitsKey,
    },
    Lark {
        grammar: String,
        limits: ParserLimitsKey,
    },
    ClairicEbnf {
        grammar: String,
        limits: ParserLimitsKey,
    },
    GroundedText {
        source_sha256: [u8; 32],
        norm_sha256: Option<[u8; 32]>,
        nullable: bool,
    },
}

#[derive(Clone)]
enum CachedPrototype {
    LlGuidance(Arc<Matcher>),
    Suffix(Arc<SuffixDfa>),
}

struct CacheEntry {
    prototype: CachedPrototype,
    last_used: u64,
}

struct GrammarPrototypeCache {
    capacity: usize,
    clock: u64,
    entries: HashMap<GrammarCacheKey, CacheEntry>,
    #[cfg(test)]
    hits: usize,
    #[cfg(test)]
    misses: usize,
}

impl GrammarPrototypeCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            clock: 0,
            entries: HashMap::with_capacity(capacity.min(DEFAULT_GRAMMAR_CACHE_CAPACITY)),
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }

    fn get(&mut self, key: &GrammarCacheKey) -> Option<CachedPrototype> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.clock += 1;
            entry.last_used = self.clock;
            #[cfg(test)]
            {
                self.hits += 1;
            }
            Some(entry.prototype.clone())
        } else {
            #[cfg(test)]
            {
                self.misses += 1;
            }
            None
        }
    }

    fn insert(&mut self, key: GrammarCacheKey, prototype: CachedPrototype) {
        if self.capacity == 0 {
            return;
        }
        self.clock += 1;
        let tick = self.clock;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.prototype = prototype;
            entry.last_used = tick;
            return;
        }
        if self.entries.len() >= self.capacity
            && let Some(evict_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&evict_key);
        }
        self.entries.insert(
            key,
            CacheEntry {
                prototype,
                last_used: tick,
            },
        );
    }
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Serialize a JSON Schema into a cache key string preserving exact object key insertion order.
///
/// With `serde_json/preserve_order`, `llguidance` depends on insertion order not only inside
/// `"properties"` maps, but also across schema keywords such as `"properties"` vs `"allOf"`
/// (as well as literal values like `"const"`/`"enum"`). Serializing verbatim keeps cache lookups
/// exact without risking false collisions across differently ordered schemas.
fn canonical_json_schema_key(value: &serde_json::Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// Grammar specification supported by [`GrammarEngine`].
#[derive(Debug, Clone)]
pub enum GrammarSpec {
    /// JSON Schema constraint compiled by `llguidance`.
    JsonSchema(serde_json::Value),
    /// Native `llguidance` Lark grammar.
    Lark(String),
    /// Clairic / llama.cpp GBNF (`root ::= ...`) translated to Lark and compiled by `llguidance`.
    ClairicEbnf(String),
    /// Direct byte-level JSON-quoted substring suffix automaton over `source`
    /// (and optional `normalized_source`), optionally allowing `"null"`.
    GroundedText {
        source: String,
        normalized_source: Option<String>,
        nullable: bool,
    },
}

/// Shared grammar compilation engine bound to a model's tokenizer and stop tokens.
///
/// Construct once per model/tokenizer and reuse across requests via [`GrammarEngine::compile`].
#[derive(Clone)]
pub struct GrammarEngine {
    factory: Arc<ParserFactory>,
    tok_env: TokEnv,
    vocab_size: usize,
    eos_token_id: u32,
    stop_token_ids: Vec<u32>,
    cache: Arc<Mutex<GrammarPrototypeCache>>,
}

impl GrammarEngine {
    /// Create a [`GrammarEngine`] directly from a HuggingFace `mlx_tokenizer::Tokenizer`.
    pub fn new(
        tokenizer: Arc<Tokenizer>,
        vocab_size: usize,
        eos_token_id: u32,
        stop_token_ids: Vec<u32>,
    ) -> Result<Self> {
        let mut stops = Vec::with_capacity(stop_token_ids.len() + 1);
        stops.push(eos_token_id);
        for &id in &stop_token_ids {
            if (id as usize) < vocab_size && !stops.contains(&id) {
                stops.push(id);
            }
        }

        let tok_env = build_tok_env(tokenizer, vocab_size, eos_token_id, &stops)?;
        let mut factory = ParserFactory::new_simple(&tok_env).map_err(|e| {
            ClairicError::from_reason(format!("Failed to build llguidance factory: {e}"))
        })?;
        factory.quiet();

        Ok(Self {
            factory: Arc::new(factory),
            tok_env,
            vocab_size,
            eos_token_id,
            stop_token_ids: stops,
            cache: Arc::new(Mutex::new(GrammarPrototypeCache::new(
                DEFAULT_GRAMMAR_CACHE_CAPACITY,
            ))),
        })
    }

    #[cfg(test)]
    fn with_cache_capacity(&self, capacity: usize) -> Self {
        Self {
            factory: Arc::clone(&self.factory),
            tok_env: self.tok_env.clone(),
            vocab_size: self.vocab_size,
            eos_token_id: self.eos_token_id,
            stop_token_ids: self.stop_token_ids.clone(),
            cache: Arc::new(Mutex::new(GrammarPrototypeCache::new(capacity))),
        }
    }

    #[cfg(test)]
    fn cache_stats(&self) -> (usize, usize, usize) {
        let cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        (cache.entries.len(), cache.hits, cache.misses)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn stop_token_ids(&self) -> &[u32] {
        &self.stop_token_ids
    }

    pub fn tok_env(&self) -> &TokEnv {
        &self.tok_env
    }

    /// Compile a [`GrammarSpec`] into an independent per-sequence [`GrammarMatcher`].
    pub fn compile(&self, spec: &GrammarSpec) -> Result<GrammarMatcher> {
        self.compile_with_limits(spec, None)
    }

    /// Compile a [`GrammarSpec`] with optional custom `llguidance::api::ParserLimits`.
    pub fn compile_with_limits(
        &self,
        spec: &GrammarSpec,
        limits: Option<ParserLimits>,
    ) -> Result<GrammarMatcher> {
        let limits_key =
            ParserLimitsKey::from(limits.as_ref().unwrap_or_else(|| self.factory.limits()));
        let key = match spec {
            GrammarSpec::JsonSchema(schema) => GrammarCacheKey::JsonSchema {
                canonical_json: canonical_json_schema_key(schema),
                limits: limits_key,
            },
            GrammarSpec::Lark(lark) => GrammarCacheKey::Lark {
                grammar: lark.clone(),
                limits: limits_key,
            },
            GrammarSpec::ClairicEbnf(ebnf) => GrammarCacheKey::ClairicEbnf {
                grammar: ebnf.clone(),
                limits: limits_key,
            },
            GrammarSpec::GroundedText {
                source,
                normalized_source,
                nullable,
            } => {
                let norm_str = normalized_source
                    .as_deref()
                    .filter(|&n| n != source.as_str() && !n.is_empty());
                GrammarCacheKey::GroundedText {
                    source_sha256: sha256_bytes(source.as_bytes()),
                    norm_sha256: norm_str.map(|n| sha256_bytes(n.as_bytes())),
                    nullable: *nullable,
                }
            }
        };

        // Look up cached prototype under lock, then immediately release the lock before
        // calling `deep_clone()` so parallel workers never serialize on the cache mutex.
        let cached = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.get(&key)
        };

        let backend = match cached {
            Some(CachedPrototype::LlGuidance(proto)) => {
                MatcherBackend::LlGuidance(Box::new(proto.deep_clone()))
            }
            Some(CachedPrototype::Suffix(dfa)) => {
                MatcherBackend::Suffix(SuffixAutomatonMasker::from_dfa(
                    self.tok_env.clone(),
                    dfa,
                    self.stop_token_ids.clone(),
                ))
            }
            None => match spec {
                GrammarSpec::JsonSchema(schema) => {
                    let grm = TopLevelGrammar::from_json_schema(schema.clone());
                    let proto = Arc::new(self.build_llg_matcher(grm, limits)?);
                    {
                        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache.insert(key, CachedPrototype::LlGuidance(Arc::clone(&proto)));
                    }
                    MatcherBackend::LlGuidance(Box::new(proto.deep_clone()))
                }
                GrammarSpec::Lark(lark) => {
                    let grm = TopLevelGrammar::from_lark(lark.clone());
                    let proto = Arc::new(self.build_llg_matcher(grm, limits)?);
                    {
                        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache.insert(key, CachedPrototype::LlGuidance(Arc::clone(&proto)));
                    }
                    MatcherBackend::LlGuidance(Box::new(proto.deep_clone()))
                }
                GrammarSpec::ClairicEbnf(ebnf) => {
                    let lark = clairic_ebnf_to_lark(ebnf)?;
                    let grm = TopLevelGrammar::from_lark(lark);
                    let proto = Arc::new(self.build_llg_matcher(grm, limits)?);
                    {
                        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache.insert(key, CachedPrototype::LlGuidance(Arc::clone(&proto)));
                    }
                    MatcherBackend::LlGuidance(Box::new(proto.deep_clone()))
                }
                GrammarSpec::GroundedText {
                    source,
                    normalized_source,
                    nullable,
                } => {
                    let dfa = Arc::new(SuffixDfa::new(
                        source,
                        normalized_source.as_deref(),
                        *nullable,
                    ));
                    {
                        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache.insert(key, CachedPrototype::Suffix(Arc::clone(&dfa)));
                    }
                    MatcherBackend::Suffix(SuffixAutomatonMasker::from_dfa(
                        self.tok_env.clone(),
                        dfa,
                        self.stop_token_ids.clone(),
                    ))
                }
            },
        };

        Ok(GrammarMatcher {
            backend,
            vocab_size: self.vocab_size,
            stop_token_ids: self.stop_token_ids.clone(),
        })
    }

    fn build_llg_matcher(
        &self,
        grammar: TopLevelGrammar,
        limits: Option<ParserLimits>,
    ) -> Result<Matcher> {
        let parser = match limits {
            Some(custom_limits) => self.factory.create_parser_from_init_ext(
                llguidance::api::GrammarInit::Serialized(grammar),
                llguidance::Logger::new(0, 0),
                toktrie::InferenceCapabilities::default(),
                custom_limits,
            ),
            None => self.factory.create_parser(grammar),
        }
        .map_err(|e| ClairicError::from_reason(format!("Grammar compilation failed: {e}")))?;

        let matcher = Matcher::new(Ok(parser));
        if let Some(err) = matcher.get_error() {
            return Err(ClairicError::from_reason(format!(
                "Grammar matcher initialization failed: {err}"
            )));
        }
        Ok(matcher)
    }
}

enum MatcherBackend {
    LlGuidance(Box<Matcher>),
    Suffix(SuffixAutomatonMasker),
}

impl Clone for MatcherBackend {
    fn clone(&self) -> Self {
        match self {
            // CRITICAL: `Matcher::clone()` shares `Arc<Mutex<Box<SharedState>>>`,
            // which serializes parallel workers and can poison sibling matchers.
            // Always deep-clone so each matcher owns independent parser/lexer state.
            Self::LlGuidance(m) => Self::LlGuidance(Box::new(m.deep_clone())),
            Self::Suffix(s) => Self::Suffix(s.clone()),
        }
    }
}

/// Stateful per-sequence constrained decoding matcher.
#[derive(Clone)]
pub struct GrammarMatcher {
    backend: MatcherBackend,
    vocab_size: usize,
    stop_token_ids: Vec<u32>,
}

impl GrammarMatcher {
    /// Vocabulary size this matcher produces masks for.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns `true` when the sequence has reached a terminal state (no further
    /// grammar bytes are possible or EOS was already consumed).
    pub fn is_terminated(&self) -> bool {
        match &self.backend {
            MatcherBackend::LlGuidance(m) => m.is_stopped(),
            MatcherBackend::Suffix(s) => s.is_terminated(),
        }
    }

    /// Compute the compact `u32` bitmask (bit `i` = token `i` allowed).
    pub fn compute_allowed_bitmask(&mut self) -> Result<Vec<u32>> {
        let vob = self.compute_vob()?;
        Ok(Vec::from(vob))
    }

    /// Fill `allowed` with `true` for every token allowed at the current grammar state
    /// and `false` for disallowed tokens.
    pub fn fill_allowed_mask(&mut self, allowed: &mut [bool]) -> Result<()> {
        if allowed.len() < self.vocab_size {
            return Err(ClairicError::from_reason(format!(
                "allowed mask length {} is smaller than vocab_size {}",
                allowed.len(),
                self.vocab_size
            )));
        }
        match &mut self.backend {
            MatcherBackend::LlGuidance(m) => {
                let vob = m
                    .compute_mask_or_eos()
                    .map_err(|e| ClairicError::from_reason(format!("compute_mask failed: {e}")))?;
                allowed.fill(false);
                let vocab_size = self.vocab_size;
                vob.iter_set_entries(|idx| {
                    if idx < vocab_size {
                        allowed[idx] = true;
                    }
                });
                Ok(())
            }
            MatcherBackend::Suffix(s) => s.fill_allowed_mask(allowed),
        }
    }

    fn compute_vob(&mut self) -> Result<SimpleVob> {
        match &mut self.backend {
            MatcherBackend::LlGuidance(m) => m
                .compute_mask_or_eos()
                .map_err(|e| ClairicError::from_reason(format!("compute_mask failed: {e}"))),
            MatcherBackend::Suffix(s) => Ok(s.compute_mask()),
        }
    }

    /// Advance the matcher with a sampled token.
    ///
    /// Returns `Ok(true)` if the token was valid and accepted, `Ok(false)` if
    /// disallowed (leaving parser state intact), or `Err` on internal failure.
    pub fn accept_token(&mut self, token_id: u32) -> Result<bool> {
        if (token_id as usize) >= self.vocab_size {
            return Ok(false);
        }
        match &mut self.backend {
            MatcherBackend::LlGuidance(m) => {
                if m.is_stopped() {
                    if m.stop_reason().is_ok() && self.stop_token_ids.contains(&token_id) {
                        return Ok(true);
                    }
                    return Ok(false);
                }
                let consumed = m
                    .try_consume_tokens(&[token_id])
                    .map_err(|e| ClairicError::from_reason(format!("accept_token failed: {e}")))?;
                Ok(consumed == 1)
            }
            MatcherBackend::Suffix(s) => s.accept_token(token_id),
        }
    }
}

/// Compute allowed-token boolean masks for a batch of matchers.
///
/// Uses scoped multi-threading when `matchers.len() > 1` so batch mask computation
/// scales across CPU cores without requiring an extra thread-pool dependency.
pub fn fill_batch_allowed_masks(
    matchers: &mut [GrammarMatcher],
    vocab_size: usize,
) -> Result<Vec<Vec<bool>>> {
    if matchers.is_empty() {
        return Ok(Vec::new());
    }
    if matchers.len() == 1 {
        let mut mask = vec![false; vocab_size];
        matchers[0].fill_allowed_mask(&mut mask)?;
        return Ok(vec![mask]);
    }

    let mut masks: Vec<Vec<bool>> = (0..matchers.len())
        .map(|_| vec![false; vocab_size])
        .collect();

    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(matchers.len());

    if max_threads <= 1 {
        for (matcher, mask) in matchers.iter_mut().zip(masks.iter_mut()) {
            matcher.fill_allowed_mask(mask)?;
        }
        return Ok(masks);
    }

    let chunk_size = matchers.len().div_ceil(max_threads);
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(max_threads);
        for (m_chunk, mask_chunk) in matchers
            .chunks_mut(chunk_size)
            .zip(masks.chunks_mut(chunk_size))
        {
            handles.push(scope.spawn(move || -> Result<()> {
                for (matcher, mask) in m_chunk.iter_mut().zip(mask_chunk.iter_mut()) {
                    matcher.fill_allowed_mask(mask)?;
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(r) => r,
                Err(_) => Err(ClairicError::from_reason(
                    "Worker thread panicked during fill_batch_allowed_masks",
                )),
            })
            .collect()
    });

    for res in results {
        res?;
    }

    Ok(masks)
}

/// Compute compact `u32` allowed-token bitmasks for active rows in a batch.
///
/// Rows with `active[row] == false` are skipped and receive an empty `Vec`,
/// avoiding wasted grammar work for already-finished sequences.
pub fn fill_batch_allowed_bitmasks(
    matchers: &mut [GrammarMatcher],
    active: &[bool],
) -> Result<Vec<Vec<u32>>> {
    if matchers.is_empty() {
        return Ok(Vec::new());
    }
    if active.len() != matchers.len() {
        return Err(ClairicError::from_reason(format!(
            "active length {} != matchers length {}",
            active.len(),
            matchers.len()
        )));
    }
    let active_count = active.iter().filter(|&&a| a).count();
    if active_count == 0 {
        return Ok(vec![Vec::new(); matchers.len()]);
    }
    if active_count == 1 {
        let mut out = vec![Vec::new(); matchers.len()];
        for (i, (&is_active, matcher)) in active.iter().zip(matchers.iter_mut()).enumerate() {
            if is_active {
                out[i] = matcher.compute_allowed_bitmask()?;
            }
        }
        return Ok(out);
    }

    let mut out: Vec<Vec<u32>> = vec![Vec::new(); matchers.len()];
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(active_count);

    if max_threads <= 1 {
        for ((&is_active, matcher), dst) in
            active.iter().zip(matchers.iter_mut()).zip(out.iter_mut())
        {
            if is_active {
                *dst = matcher.compute_allowed_bitmask()?;
            }
        }
        return Ok(out);
    }

    let chunk_size = matchers.len().div_ceil(max_threads);
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(max_threads);
        for ((m_chunk, a_chunk), dst_chunk) in matchers
            .chunks_mut(chunk_size)
            .zip(active.chunks(chunk_size))
            .zip(out.chunks_mut(chunk_size))
        {
            handles.push(scope.spawn(move || -> Result<()> {
                for ((matcher, &is_active), dst) in m_chunk
                    .iter_mut()
                    .zip(a_chunk.iter())
                    .zip(dst_chunk.iter_mut())
                {
                    if is_active {
                        *dst = matcher.compute_allowed_bitmask()?;
                    }
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(r) => r,
                Err(_) => Err(ClairicError::from_reason(
                    "Worker thread panicked during fill_batch_allowed_bitmasks",
                )),
            })
            .collect()
    });

    for res in results {
        res?;
    }

    Ok(out)
}

#[inline]
fn copy_bitmask_row(bits: &[u32], row_dst: &mut [u32]) {
    let copy_len = bits.len().min(row_dst.len());
    row_dst[..copy_len].copy_from_slice(&bits[..copy_len]);
    if copy_len < row_dst.len() {
        row_dst[copy_len..].fill(0);
    }
}

/// Compute compact flat `[active_rows.len(), mask_words]` `u32` allowed-token
/// bitmasks into reusable buffer `dst`.
///
/// `active_rows` maps each local batch slot `slot in 0..active_rows.len()` to
/// its original matcher index `orig = active_rows[slot]` in `matchers`.
/// Only slots with `row_active[slot] == true` invoke the grammar matcher;
/// inactive slots have their `mask_words` slice zeroed.
///
/// Runs inline when `live_count <= 2` to avoid OS thread-spawn overhead, and
/// uses `std::thread::scope` when `live_count >= 3`.
pub fn fill_batch_allowed_bitmasks_flat(
    matchers: &mut [GrammarMatcher],
    active_rows: &[usize],
    row_active: &[bool],
    dst: &mut Vec<u32>,
    mask_words: usize,
) -> Result<()> {
    if row_active.len() != active_rows.len() {
        return Err(ClairicError::from_reason(format!(
            "row_active length {} != active_rows length {}",
            row_active.len(),
            active_rows.len()
        )));
    }
    let total_words = active_rows.len().checked_mul(mask_words).ok_or_else(|| {
        ClairicError::from_reason("fill_batch_allowed_bitmasks_flat buffer size overflow")
    })?;
    dst.resize(total_words, 0);
    if active_rows.is_empty() {
        return Ok(());
    }

    // Validate indices and reject duplicates before splitting mutable borrows.
    let mut slot_for_orig: Vec<Option<usize>> = vec![None; matchers.len()];
    let mut live_count = 0usize;
    for (slot, (&orig, &is_active)) in active_rows.iter().zip(row_active.iter()).enumerate() {
        if orig >= matchers.len() {
            return Err(ClairicError::from_reason(format!(
                "active_rows[{slot}] = {orig} out of bounds for matchers length {}",
                matchers.len()
            )));
        }
        if slot_for_orig[orig].replace(slot).is_some() {
            return Err(ClairicError::from_reason(format!(
                "duplicate matcher index {orig} in active_rows"
            )));
        }
        if is_active {
            live_count += 1;
        }
    }

    if mask_words == 0 {
        return Ok(());
    }
    if live_count == 0 {
        dst.fill(0);
        return Ok(());
    }

    let max_threads = if live_count <= 2 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(live_count)
    };

    if max_threads <= 1 {
        for ((&orig, &is_active), row_dst) in active_rows
            .iter()
            .zip(row_active.iter())
            .zip(dst.chunks_exact_mut(mask_words))
        {
            if is_active {
                let bits = matchers[orig].compute_allowed_bitmask()?;
                copy_bitmask_row(&bits, row_dst);
            } else {
                row_dst.fill(0);
            }
        }
        return Ok(());
    }

    // Split `dst` into disjoint per-slot slices, zero inactive slots, and pair
    // each live slot with its corresponding `&mut GrammarMatcher` in safe Rust.
    let mut row_slices: Vec<Option<&mut [u32]>> =
        dst.chunks_exact_mut(mask_words).map(Some).collect();
    for (slot, &is_active) in row_active.iter().enumerate() {
        if !is_active && let Some(row_dst) = row_slices[slot].take() {
            row_dst.fill(0);
        }
    }

    let mut work: Vec<(&mut GrammarMatcher, &mut [u32])> = Vec::with_capacity(live_count);
    for (orig, matcher) in matchers.iter_mut().enumerate() {
        if let Some(slot) = slot_for_orig[orig]
            && let Some(row_dst) = row_slices[slot].take()
        {
            work.push((matcher, row_dst));
        }
    }

    let chunk_size = work.len().div_ceil(max_threads);
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(max_threads);
        for chunk in work.chunks_mut(chunk_size) {
            handles.push(scope.spawn(move || -> Result<()> {
                for (matcher, row_dst) in chunk {
                    let bits = matcher.compute_allowed_bitmask()?;
                    copy_bitmask_row(&bits, row_dst);
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(r) => r,
                Err(_) => Err(ClairicError::from_reason(
                    "Worker thread panicked during fill_batch_allowed_bitmasks_flat",
                )),
            })
            .collect()
    });

    for res in results {
        res?;
    }

    Ok(())
}

/// Apply compact `u32` `bitmask` directly over `logits` without allocating a
/// full-vocab copy or `log_probs` buffer.
///
/// Iterates only set bits in `bitmask`, returning
/// `(argmax_token_id, argmax_logprob, scored_tokens)` where `scored_tokens`
/// has one `(logprob, token_id)` entry per ID in `score_token_ids`.
/// Produces bit-identical results to [`mask_and_log_softmax_row`].
pub fn mask_and_score_row_bitmask(
    logits: &[f32],
    bitmask: &[u32],
    score_token_ids: &[u32],
) -> (u32, f32, Vec<(f32, u32)>) {
    let n = logits.len();
    let max_words = bitmask.len().min(n.div_ceil(32));

    let mut max_val = f32::NEG_INFINITY;
    let mut best_id: u32 = 0;

    for (word_idx, &word) in bitmask[..max_words].iter().enumerate() {
        let mut w = word;
        let base = word_idx * 32;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            w &= w - 1;
            let idx = base + tz;
            if idx >= n {
                break;
            }
            let x = logits[idx];
            if x.is_finite() && x > max_val {
                max_val = x;
                best_id = idx as u32;
            }
        }
    }

    if !max_val.is_finite() {
        let scored = score_token_ids
            .iter()
            .map(|&tok| (f32::NEG_INFINITY, tok))
            .collect();
        return (0, f32::NEG_INFINITY, scored);
    }

    let max_f64 = f64::from(max_val);
    let mut sum_exp = 0.0_f64;
    for (word_idx, &word) in bitmask[..max_words].iter().enumerate() {
        let mut w = word;
        let base = word_idx * 32;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            w &= w - 1;
            let idx = base + tz;
            if idx >= n {
                break;
            }
            let x = logits[idx];
            if x.is_finite() {
                sum_exp += (f64::from(x) - max_f64).exp();
            }
        }
    }

    let log_sum_exp = max_f64 + sum_exp.ln();
    let best_lp = (max_f64 - log_sum_exp) as f32;

    let scored = if score_token_ids.is_empty() {
        Vec::new()
    } else {
        score_token_ids
            .iter()
            .map(|&tok| {
                let idx = tok as usize;
                let allowed = idx < n
                    && (idx / 32) < bitmask.len()
                    && ((bitmask[idx / 32] >> (idx & 31)) & 1) != 0;
                let lp = if allowed && logits[idx].is_finite() {
                    (f64::from(logits[idx]) - log_sum_exp) as f32
                } else {
                    f32::NEG_INFINITY
                };
                (lp, tok)
            })
            .collect()
    };

    (best_id, best_lp, scored)
}

/// In-place logit masking: sets disallowed positions to `-inf`.
pub fn mask_logits(logits: &mut [f32], allowed: &[bool]) {
    let common = logits.len().min(allowed.len());
    for i in 0..common {
        if !allowed[i] {
            logits[i] = f32::NEG_INFINITY;
        }
    }
    for logit in &mut logits[common..] {
        *logit = f32::NEG_INFINITY;
    }
}

/// Numerically stable `log_softmax` over a logit row (uses `f64` reduction
/// for accuracy across 150k-250k vocabularies). Non-finite inputs map to `-inf`.
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let mut max_val = f32::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() && x > max_val {
            max_val = x;
        }
    }
    if !max_val.is_finite() {
        return vec![f32::NEG_INFINITY; logits.len()];
    }

    let max_f64 = f64::from(max_val);
    let mut sum_exp = 0.0_f64;
    for &x in logits {
        if x.is_finite() {
            sum_exp += (f64::from(x) - max_f64).exp();
        }
    }
    let log_sum_exp = max_f64 + sum_exp.ln();

    logits
        .iter()
        .map(|&x| {
            if x.is_finite() {
                (f64::from(x) - log_sum_exp) as f32
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect()
}

/// Apply `allowed` mask to `logits`, compute numerically stable `log_softmax`,
/// and return `(argmax_token_id, argmax_logprob, full_log_probs)`.
///
/// Argmax is taken over raw masked logits (lowest index on exact ties),
/// matching upstream `mlx_engine.py:804` (`masked.argmax(axis=-1)`) and
/// [`mask_and_score_row_bitmask`].
///
/// Callers can index `full_log_probs[score_id as usize]` directly to read
/// step-0 constrained logprobs for arbitrary candidate token IDs.
pub fn mask_and_log_softmax_row(logits: &[f32], allowed: &[bool]) -> (u32, f32, Vec<f32>) {
    let mut masked = logits.to_vec();
    mask_logits(&mut masked, allowed);
    let log_probs = log_softmax(&masked);

    let mut best_id: u32 = 0;
    let mut best_raw = f32::NEG_INFINITY;
    for (idx, &x) in masked.iter().enumerate() {
        if x.is_finite() && x > best_raw {
            best_raw = x;
            best_id = idx as u32;
        }
    }
    let best_lp = if best_raw.is_finite() {
        log_probs
            .get(best_id as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY)
    } else {
        f32::NEG_INFINITY
    };

    (best_id, best_lp, log_probs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::time::Instant;

    fn load_clef_engine() -> GrammarEngine {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../__test__/fixtures/clef/tokenizer.json");
        let tok = Arc::new(Tokenizer::from_file(&path).expect("load clef tokenizer.json"));
        let vocab_size = tok.get_vocab_size(true);
        GrammarEngine::new(tok, vocab_size, 0, vec![0]).expect("build GrammarEngine")
    }

    fn run_sequence(engine: &GrammarEngine, spec: &GrammarSpec, text: &str) -> bool {
        let mut matcher = engine.compile(spec).expect("compile grammar");
        let tokens = engine.tok_env().tokenize(text);
        let mut allowed = vec![false; engine.vocab_size()];

        for tok in tokens {
            if matcher.is_terminated() {
                return false;
            }
            matcher.fill_allowed_mask(&mut allowed).expect("fill mask");
            if !allowed[tok as usize] {
                return false;
            }
            if !matcher.accept_token(tok).expect("accept_token") {
                return false;
            }
        }

        // Verify EOS is allowed at the end of the sequence.
        matcher.fill_allowed_mask(&mut allowed).expect("final mask");
        if !allowed[engine.eos_token_id() as usize] {
            return false;
        }
        matcher
            .accept_token(engine.eos_token_id())
            .expect("accept eos")
            && matcher.is_terminated()
    }

    #[test]
    fn test_json_schema_constraints() {
        let engine = load_clef_engine();

        // 1. boolean
        let bool_spec = GrammarSpec::JsonSchema(json!({ "type": "boolean" }));
        assert!(run_sequence(&engine, &bool_spec, "true"));
        assert!(run_sequence(&engine, &bool_spec, "false"));
        assert!(!run_sequence(&engine, &bool_spec, "null"));
        assert!(!run_sequence(&engine, &bool_spec, "\"true\""));

        // 2. number
        let num_spec = GrammarSpec::JsonSchema(json!({ "type": "number" }));
        assert!(run_sequence(&engine, &num_spec, "42"));
        assert!(run_sequence(&engine, &num_spec, "-12.5"));
        assert!(!run_sequence(&engine, &num_spec, "\"42\""));
        assert!(!run_sequence(&engine, &num_spec, "abc"));

        // 3. string
        let str_spec = GrammarSpec::JsonSchema(json!({ "type": "string" }));
        assert!(run_sequence(&engine, &str_spec, r#""hello world""#));
        assert!(!run_sequence(&engine, &str_spec, "123"));

        // 4. enum
        let enum_spec = GrammarSpec::JsonSchema(json!({
            "enum": ["low", "medium", "high"]
        }));
        assert!(run_sequence(&engine, &enum_spec, r#""medium""#));
        assert!(!run_sequence(&engine, &enum_spec, r#""critical""#));

        // 5. object
        let obj_spec = GrammarSpec::JsonSchema(json!({
            "type": "object",
            "properties": {
                "ok": { "type": "boolean" },
                "score": { "type": "number" }
            },
            "required": ["ok", "score"],
            "additionalProperties": false
        }));
        assert!(run_sequence(
            &engine,
            &obj_spec,
            r#"{"ok":true,"score":0.95}"#
        ));
        assert!(!run_sequence(
            &engine,
            &obj_spec,
            r#"{"ok":"yes","score":1}"#
        ));

        // 6. anyOf (nullable string)
        let any_of_spec = GrammarSpec::JsonSchema(json!({
            "anyOf": [{ "type": "string" }, { "type": "null" }]
        }));
        assert!(run_sequence(&engine, &any_of_spec, r#""extracted""#));
        assert!(run_sequence(&engine, &any_of_spec, "null"));
        assert!(!run_sequence(&engine, &any_of_spec, "true"));

        // 7. array of {label: string}
        let arr_spec = GrammarSpec::JsonSchema(json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": { "label": { "type": "string" } },
                "required": ["label"],
                "additionalProperties": false
            }
        }));
        assert!(run_sequence(
            &engine,
            &arr_spec,
            r#"[{"label":"alpha"},{"label":"beta"}]"#
        ));
        assert!(!run_sequence(&engine, &arr_spec, r#"[{"label":123}]"#));
    }

    #[test]
    fn test_all_four_clairic_ebnf_templates() {
        let engine = load_clef_engine();

        // Template 1: Number literal alternation
        let num_ebnf = GrammarSpec::ClairicEbnf(r#"root ::= "12.5" | "100" | "null""#.to_string());
        assert!(run_sequence(&engine, &num_ebnf, "12.5"));
        assert!(run_sequence(&engine, &num_ebnf, "100"));
        assert!(run_sequence(&engine, &num_ebnf, "null"));
        assert!(!run_sequence(&engine, &num_ebnf, "99"));

        // Template 2: ISO date alternation
        let date_ebnf =
            GrammarSpec::ClairicEbnf(r#"root ::= "\"2024-03-15\"" | "null""#.to_string());
        assert!(run_sequence(&engine, &date_ebnf, r#""2024-03-15""#));
        assert!(run_sequence(&engine, &date_ebnf, "null"));
        assert!(!run_sequence(&engine, &date_ebnf, r#""2024-03-16""#));

        // Template 3: Boolean-or-null
        let bool_ebnf =
            GrammarSpec::ClairicEbnf(r#"root ::= "true" | "false" | "null""#.to_string());
        assert!(run_sequence(&engine, &bool_ebnf, "true"));
        assert!(run_sequence(&engine, &bool_ebnf, "false"));
        assert!(run_sequence(&engine, &bool_ebnf, "null"));
        assert!(!run_sequence(&engine, &bool_ebnf, "maybe"));

        // Template 4: Suffix-automaton DAG
        let dag_ebnf = GrammarSpec::ClairicEbnf(suffix_masker::build_clairic_ebnf_for_text(
            "cat\ndog",
            Some("cat dog"),
            true,
        ));
        assert!(run_sequence(&engine, &dag_ebnf, "null"));
        assert!(run_sequence(&engine, &dag_ebnf, r#""cat""#));
        assert!(run_sequence(&engine, &dag_ebnf, r#""cat\ndog""#));
        assert!(run_sequence(&engine, &dag_ebnf, r#""cat dog""#));
        assert!(!run_sequence(&engine, &dag_ebnf, r#""bird""#));
    }

    #[test]
    fn test_batch_masks_and_log_softmax_row() {
        let engine = load_clef_engine();
        let mut matchers = vec![
            engine
                .compile(&GrammarSpec::ClairicEbnf(
                    r#"root ::= "true" | "false""#.to_string(),
                ))
                .expect("m0"),
            engine
                .compile(&GrammarSpec::GroundedText {
                    source: "hello".to_string(),
                    normalized_source: None,
                    nullable: true,
                })
                .expect("m1"),
            engine
                .compile(&GrammarSpec::JsonSchema(json!({ "type": "number" })))
                .expect("m2"),
        ];

        let masks =
            fill_batch_allowed_masks(&mut matchers, engine.vocab_size()).expect("batch masks");
        assert_eq!(masks.len(), 3);
        for mask in &masks {
            assert_eq!(mask.len(), engine.vocab_size());
            assert!(mask.iter().any(|&b| b));
        }

        // Verify mask_and_log_softmax_row
        let logits = vec![1.0_f32, 3.0, 2.0, 10.0];
        let allowed = vec![true, true, false, false];
        let (best_id, best_lp, lps) = mask_and_log_softmax_row(&logits, &allowed);
        assert_eq!(best_id, 1);
        assert!(lps[2].is_infinite() && lps[2].is_sign_negative());
        assert!(lps[3].is_infinite() && lps[3].is_sign_negative());
        // exp(lps[0]) + exp(lps[1]) == 1.0
        let prob_sum = lps[0].exp() + lps[1].exp();
        assert!((prob_sum - 1.0).abs() < 1e-6);
        assert!((best_lp - lps[1]).abs() < 1e-6);
    }

    #[test]
    fn test_4096_char_grounded_text_and_benchmark_vs_llguidance_lark() {
        let engine = load_clef_engine();

        // Build a realistic 4,096-character document with newlines, quotes, and numbers.
        let paragraph = "Section 1: The quick brown fox jumps over 42 lazy dogs.\n  \"Quoted text\" with extra   spaces, 2024-03-15, and $1,234.56.\n";
        let mut raw_source = String::with_capacity(4096 + paragraph.len());
        let mut idx = 0usize;
        while raw_source.len() < 4096 {
            raw_source.push_str(&format!("[{idx:03}] {paragraph}"));
            idx += 1;
        }
        raw_source.truncate(4096);
        let norm_source: String = raw_source.split_whitespace().collect::<Vec<_>>().join(" ");

        // 1. Direct SuffixAutomatonMasker timing & accuracy
        let spec = GrammarSpec::GroundedText {
            source: raw_source.clone(),
            normalized_source: Some(norm_source.clone()),
            nullable: true,
        };
        let t_compile = Instant::now();
        let mut direct_matcher = engine.compile(&spec).expect("compile 4096 GroundedText");
        let direct_compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

        let target = r#""The quick brown fox jumps over 42 lazy dogs.""#;
        let target_tokens = engine.tok_env().tokenize(target);
        let mut allowed = vec![false; engine.vocab_size()];
        let t_steps = Instant::now();
        for &tok in &target_tokens {
            direct_matcher
                .fill_allowed_mask(&mut allowed)
                .expect("direct mask");
            assert!(allowed[tok as usize]);
            assert!(direct_matcher.accept_token(tok).expect("direct accept"));
        }
        let direct_step_us =
            (t_steps.elapsed().as_secs_f64() * 1_000_000.0) / (target_tokens.len() as f64);
        assert!(direct_matcher.is_terminated());

        // Verify normalized substring and null also accepted, hallucination rejected
        assert!(run_sequence(
            &engine,
            &spec,
            r#""\"Quoted text\" with extra spaces, 2024-03-15""#
        ));
        assert!(run_sequence(&engine, &spec, "null"));
        assert!(!run_sequence(
            &engine,
            &spec,
            r#""The quick brown unicorn""#
        ));

        // 2. Compare llguidance Lark on the equivalent 4,096-char suffix-automaton DAG.
        //    Note: llguidance's Lark compiler recurses over rule DAG depth, which overflows
        //    the default 2 MiB test thread stack on ~12k-rule DAGs; run on a 64 MiB stack
        //    to measure actual compile/step latency without crashing the test harness.
        let ebnf_4k =
            suffix_masker::build_clairic_ebnf_for_text(&raw_source, Some(&norm_source), true);
        let rule_count = ebnf_4k.lines().count();
        let engine_clone = engine.clone();
        let target_tokens_clone = target_tokens.clone();
        let llg_summary = std::thread::Builder::new()
            .name("llg-4k-bench".to_string())
            .stack_size(64 * 1024 * 1024)
            .spawn(move || {
                let t_llg = Instant::now();
                let llg_res = engine_clone.compile(&GrammarSpec::ClairicEbnf(ebnf_4k));
                let llg_compile_ms = t_llg.elapsed().as_secs_f64() * 1000.0;
                match llg_res {
                    Ok(mut m) => {
                        let mut allowed_llg = vec![false; engine_clone.vocab_size()];
                        let t_m = Instant::now();
                        let mut ok = true;
                        for &tok in &target_tokens_clone {
                            if m.fill_allowed_mask(&mut allowed_llg).is_err()
                                || !allowed_llg[tok as usize]
                                || !m.accept_token(tok).unwrap_or(false)
                            {
                                ok = false;
                                break;
                            }
                        }
                        let step_us = (t_m.elapsed().as_secs_f64() * 1_000_000.0)
                            / (target_tokens_clone.len() as f64);
                        format!(
                            "OK (64MiB stack) compile={llg_compile_ms:.2}ms step={step_us:.1}us matched={ok}"
                        )
                    }
                    Err(e) => format!("ERR (64MiB stack) compile={llg_compile_ms:.2}ms ({e})"),
                }
            })
            .expect("spawn 64MiB bench thread")
            .join()
            .expect("join 64MiB bench thread");

        eprintln!(
            "[4096-char GroundedText benchmark] rules={rule_count} | \
             Direct SuffixAutomatonMasker: compile={direct_compile_ms:.2}ms step={direct_step_us:.1}us | \
             llguidance Lark: {llg_summary}"
        );
    }

    #[test]
    fn bitmask_scoring_matches_dense_mask_and_log_softmax_row_bit_for_bit() {
        let logits: Vec<f32> = (0..130)
            .map(|i| match i {
                7 => f32::NAN,
                19 => f32::NEG_INFINITY,
                33 | 64 => 4.25, // deliberate tie: lower index 33 must win
                97 => f32::INFINITY,
                _ => ((i as f32) * 0.37).sin() * 3.0 - 0.5,
            })
            .collect();

        let mut allowed = vec![false; logits.len()];
        let mut bitmask = vec![0u32; logits.len().div_ceil(32)];
        for idx in [0, 3, 7, 19, 31, 32, 33, 64, 65, 97, 127, 129] {
            allowed[idx] = true;
            bitmask[idx / 32] |= 1u32 << (idx & 31);
        }

        let score_ids = [0u32, 1, 7, 33, 64, 129, 999];
        let (dense_id, dense_lp, dense_lps) = mask_and_log_softmax_row(&logits, &allowed);
        let (bit_id, bit_lp, bit_scored) =
            mask_and_score_row_bitmask(&logits, &bitmask, &score_ids);

        assert_eq!(bit_id, dense_id);
        assert_eq!(bit_id, 33);
        assert_eq!(bit_lp.to_bits(), dense_lp.to_bits());
        assert_eq!(bit_scored.len(), score_ids.len());
        for (lp, tok) in bit_scored {
            let expected = dense_lps
                .get(tok as usize)
                .copied()
                .unwrap_or(f32::NEG_INFINITY);
            assert_eq!(lp.to_bits(), expected.to_bits(), "mismatch for token {tok}");
        }

        // Empty score_ids on step > 0 returns empty Vec while preserving argmax & logprob.
        let (bit_id2, bit_lp2, empty_scored) = mask_and_score_row_bitmask(&logits, &bitmask, &[]);
        assert_eq!(bit_id2, dense_id);
        assert_eq!(bit_lp2.to_bits(), dense_lp.to_bits());
        assert!(empty_scored.is_empty());

        // All-masked bitmask returns (0, -inf, all -inf).
        let (zero_id, zero_lp, zero_scored) =
            mask_and_score_row_bitmask(&logits, &[0u32; 5], &[3, 33]);
        assert_eq!(zero_id, 0);
        assert!(zero_lp.is_infinite() && zero_lp.is_sign_negative());
        assert!(
            zero_scored
                .iter()
                .all(|&(lp, _)| lp.is_infinite() && lp.is_sign_negative())
        );

        // Near-tie where both FP32 log-probabilities round to the same value:
        // both dense and sparse scoring must select token 1 (higher raw logit),
        // matching upstream `masked.argmax(axis=-1)`.
        let near_tie_logits = [0.0_f32, 1e-8_f32];
        let near_tie_allowed = [true, true];
        let near_tie_bits = [0b11_u32];
        let (nt_dense_id, nt_dense_lp, _) =
            mask_and_log_softmax_row(&near_tie_logits, &near_tie_allowed);
        let (nt_bit_id, nt_bit_lp, nt_scored) =
            mask_and_score_row_bitmask(&near_tie_logits, &near_tie_bits, &[0, 1]);
        assert_eq!(nt_dense_id, 1);
        assert_eq!(nt_bit_id, 1);
        assert_eq!(nt_bit_lp.to_bits(), nt_dense_lp.to_bits());
        assert_eq!(nt_scored.len(), 2);

        // fill_batch_allowed_bitmasks skips inactive rows.
        let engine = load_clef_engine();
        let spec = GrammarSpec::JsonSchema(json!({"type": ["boolean", "null"]}));
        let mut matchers = vec![
            engine.compile(&spec).expect("m0"),
            engine.compile(&spec).expect("m1"),
            engine.compile(&spec).expect("m2"),
        ];
        let batch =
            fill_batch_allowed_bitmasks(&mut matchers, &[true, false, true]).expect("batch masks");
        assert_eq!(batch.len(), 3);
        assert!(!batch[0].is_empty());
        assert!(batch[1].is_empty(), "inactive row must be skipped");
        assert_eq!(batch[0], batch[2]);
    }

    #[test]
    fn fill_batch_allowed_bitmasks_flat_matches_per_row_and_reuses_buffer() {
        let engine = load_clef_engine();
        let mask_words = engine.vocab_size().div_ceil(32);
        let specs = [
            GrammarSpec::JsonSchema(json!({"type": "boolean"})),
            GrammarSpec::JsonSchema(json!({"type": "number"})),
            GrammarSpec::JsonSchema(json!({"type": "string"})),
            GrammarSpec::GroundedText {
                source: "hello world".to_string(),
                normalized_source: None,
                nullable: true,
            },
        ];
        let mut matchers_flat: Vec<GrammarMatcher> = specs
            .iter()
            .map(|s| engine.compile(s).expect("compile flat"))
            .collect();
        let mut matchers_ref: Vec<GrammarMatcher> = specs
            .iter()
            .map(|s| engine.compile(s).expect("compile ref"))
            .collect();

        // Parallel path (live_count == 3 >= 3) with one inactive row.
        let mut dst = vec![u32::MAX; 4 * mask_words];
        let row_active = [true, false, true, true];
        fill_batch_allowed_bitmasks_flat(
            &mut matchers_flat,
            &[0, 1, 2, 3],
            &row_active,
            &mut dst,
            mask_words,
        )
        .expect("flat parallel");
        let ref_masks =
            fill_batch_allowed_bitmasks(&mut matchers_ref, &row_active).expect("ref parallel");
        assert_eq!(dst.len(), 4 * mask_words);
        for slot in 0..4 {
            let row = &dst[slot * mask_words..(slot + 1) * mask_words];
            if row_active[slot] {
                assert_eq!(row, ref_masks[slot].as_slice(), "slot {slot} mismatch");
            } else {
                assert!(
                    row.iter().all(|&w| w == 0),
                    "inactive slot {slot} must be zeroed"
                );
            }
        }

        // Inline path (live_count == 2 <= 2) over a compacted subset reusing `dst`.
        let cap_before = dst.capacity();
        fill_batch_allowed_bitmasks_flat(
            &mut matchers_flat,
            &[3, 0],
            &[true, true],
            &mut dst,
            mask_words,
        )
        .expect("flat compacted inline");
        assert_eq!(dst.len(), 2 * mask_words);
        assert_eq!(dst.capacity(), cap_before);
        assert_eq!(&dst[..mask_words], ref_masks[3].as_slice());
        assert_eq!(&dst[mask_words..2 * mask_words], ref_masks[0].as_slice());

        // Single active row with previously dirty slot zeroed cleanly.
        fill_batch_allowed_bitmasks_flat(
            &mut matchers_flat,
            &[0, 2],
            &[false, true],
            &mut dst,
            mask_words,
        )
        .expect("flat single active");
        assert!(dst[..mask_words].iter().all(|&w| w == 0));
        assert_eq!(&dst[mask_words..2 * mask_words], ref_masks[2].as_slice());

        // Validation errors.
        assert!(
            fill_batch_allowed_bitmasks_flat(
                &mut matchers_flat,
                &[0, 0],
                &[true, true],
                &mut dst,
                mask_words
            )
            .is_err()
        );
        assert!(
            fill_batch_allowed_bitmasks_flat(
                &mut matchers_flat,
                &[99],
                &[true],
                &mut dst,
                mask_words
            )
            .is_err()
        );
        assert!(
            fill_batch_allowed_bitmasks_flat(
                &mut matchers_flat,
                &[0],
                &[true, false],
                &mut dst,
                mask_words
            )
            .is_err()
        );
    }

    #[test]
    fn prototype_cache_hit_matches_fresh_compilation_and_respects_property_order() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GrammarEngine>();

        let engine = load_clef_engine();
        let fresh_engine = engine.with_cache_capacity(0);

        let obj_spec = GrammarSpec::JsonSchema(json!({
            "type": "object",
            "properties": {
                "ok": { "type": "boolean" },
                "score": { "type": "number" }
            },
            "required": ["ok", "score"],
            "additionalProperties": false
        }));
        // Identical schema with identical key insertion order -> cache hit.
        let obj_spec_identical = GrammarSpec::JsonSchema(json!({
            "type": "object",
            "properties": {
                "ok": { "type": "boolean" },
                "score": { "type": "number" }
            },
            "required": ["ok", "score"],
            "additionalProperties": false
        }));
        // Different `properties` order -> llguidance enforces key order, MUST NOT collide!
        let obj_spec_swapped_props = GrammarSpec::JsonSchema(json!({
            "type": "object",
            "properties": {
                "score": { "type": "number" },
                "ok": { "type": "boolean" }
            },
            "required": ["ok", "score"],
            "additionalProperties": false
        }));

        let lark_spec = GrammarSpec::Lark(r#"start: "yes" | "no""#.to_string());
        let ebnf_spec =
            GrammarSpec::ClairicEbnf(r#"root ::= "alpha" | "beta" | "null""#.to_string());
        let grounded_spec = GrammarSpec::GroundedText {
            source: "Acme Corp\nTotal: $42.00".to_string(),
            normalized_source: Some("Acme Corp Total: $42.00".to_string()),
            nullable: true,
        };

        let cases: [(&GrammarSpec, &str); 4] = [
            (&obj_spec, r#"{"ok":true,"score":0.95}"#),
            (&lark_spec, "yes"),
            (&ebnf_spec, "beta"),
            (&grounded_spec, r#""Total: $42.00""#),
        ];

        for (spec, sample) in cases {
            let mut m_fresh = fresh_engine.compile(spec).expect("fresh compile");
            let mut m_miss = engine.compile(spec).expect("cache miss compile");
            let mut m_hit = engine.compile(spec).expect("cache hit compile");

            let tokens = engine.tok_env().tokenize(sample);
            for tok in tokens {
                let bits_fresh = m_fresh.compute_allowed_bitmask().expect("fresh bits");
                let bits_miss = m_miss.compute_allowed_bitmask().expect("miss bits");
                let bits_hit = m_hit.compute_allowed_bitmask().expect("hit bits");
                assert_eq!(bits_fresh, bits_miss);
                assert_eq!(bits_fresh, bits_hit);
                assert!(m_fresh.accept_token(tok).expect("fresh accept"));
                assert!(m_miss.accept_token(tok).expect("miss accept"));
                assert!(m_hit.accept_token(tok).expect("hit accept"));
            }
            let eos = engine.eos_token_id();
            assert_eq!(
                m_fresh.compute_allowed_bitmask().expect("fresh eos bits"),
                m_hit.compute_allowed_bitmask().expect("hit eos bits")
            );
            assert!(m_fresh.accept_token(eos).expect("fresh eos"));
            assert!(m_miss.accept_token(eos).expect("miss eos"));
            assert!(m_hit.accept_token(eos).expect("hit eos"));
            assert!(m_hit.is_terminated());
        }

        // Verify GroundedText shares the exact underlying Arc<SuffixDfa> across compiles.
        let g1 = engine.compile(&grounded_spec).expect("g1");
        let g2 = engine.compile(&grounded_spec).expect("g2");
        match (&g1.backend, &g2.backend) {
            (MatcherBackend::Suffix(s1), MatcherBackend::Suffix(s2)) => {
                assert!(Arc::ptr_eq(s1.dfa_arc(), s2.dfa_arc()));
            }
            _ => panic!("expected Suffix backend"),
        }

        // Identical schema hits the cached entry; swapped `properties` keys miss
        // and enforce the swapped JSON property order.
        let (len_before, hits_before, misses_before) = engine.cache_stats();
        let _identical = engine
            .compile(&obj_spec_identical)
            .expect("identical schema hit");
        let (len_after_hit, hits_after_hit, misses_after_hit) = engine.cache_stats();
        assert_eq!(len_after_hit, len_before);
        assert_eq!(hits_after_hit, hits_before + 1);
        assert_eq!(misses_after_hit, misses_before);

        assert!(run_sequence(
            &engine,
            &obj_spec_swapped_props,
            r#"{"score":0.95,"ok":true}"#
        ));
        assert!(!run_sequence(
            &engine,
            &obj_spec_swapped_props,
            r#"{"ok":true,"score":0.95}"#
        ));
        let (len_after_swap, _, misses_after_swap) = engine.cache_stats();
        assert_eq!(len_after_swap, len_before + 1);
        assert_eq!(misses_after_swap, misses_before + 1);

        // Distinct ParserLimits must not collide with default limits.
        let custom_limits = ParserLimits {
            max_items_in_row: 1234,
            ..ParserLimits::default()
        };
        let _custom = engine
            .compile_with_limits(&obj_spec, Some(custom_limits))
            .expect("custom limits compile");
        let (len_after_limits, _, misses_after_limits) = engine.cache_stats();
        assert_eq!(len_after_limits, len_after_swap + 1);
        assert_eq!(misses_after_limits, misses_after_swap + 1);
    }

    #[test]
    fn cached_matchers_advance_independently_in_parallel_threads() {
        let engine = load_clef_engine();
        let spec = GrammarSpec::JsonSchema(json!({
            "type": "object",
            "properties": {
                "flag": { "type": "boolean" },
                "value": { "type": "number" }
            },
            "required": ["flag", "value"],
            "additionalProperties": false
        }));

        // Warm cache, then instantiate 6 matchers from the same cached prototype plus 2 clones.
        let mut m0 = engine.compile(&spec).expect("warm compile");
        let sequences = [
            r#"{"flag":true,"value":1}"#,
            r#"{"flag":false,"value":25}"#,
            r#"{"flag":true,"value":-3.5}"#,
            r#"{"flag":false,"value":0}"#,
            r#"{"flag":true,"value":999}"#,
            r#"{"flag":false,"value":42.25}"#,
            r#"{"flag":true,"value":7}"#,
            r#"{"flag":false,"value":88}"#,
        ];

        let mut matchers: Vec<GrammarMatcher> = (0..6)
            .map(|_| engine.compile(&spec).expect("cached compile"))
            .collect();
        // Also verify `GrammarMatcher::clone()` produces independent deep-cloned state.
        matchers.push(m0.clone());
        matchers.push(m0.clone());

        // Advance `m0` partially before threads start; clones & cached matchers must remain at start.
        let prefix_tokens = engine.tok_env().tokenize(r#"{"flag":true"#);
        for &tok in &prefix_tokens {
            let _ = m0.compute_allowed_bitmask().expect("m0 mask");
            assert!(m0.accept_token(tok).expect("m0 accept"));
        }

        // Run all 8 matchers concurrently across OS threads on distinct sequences.
        let tok_env = engine.tok_env().clone();
        let eos = engine.eos_token_id();
        std::thread::scope(|scope| {
            let handles: Vec<_> = matchers
                .into_iter()
                .zip(sequences)
                .map(|(mut matcher, seq)| {
                    let env = tok_env.clone();
                    scope.spawn(move || {
                        let toks = env.tokenize(seq);
                        for tok in toks {
                            let bits = matcher.compute_allowed_bitmask().expect("thread mask");
                            let idx = tok as usize;
                            assert!(
                                (bits[idx / 32] >> (idx & 31)) & 1 != 0,
                                "token {tok} should be allowed for {seq}"
                            );
                            assert!(
                                matcher.accept_token(tok).expect("thread accept"),
                                "failed to accept token {tok} for {seq}"
                            );
                        }
                        let final_bits = matcher.compute_allowed_bitmask().expect("final mask");
                        let eos_idx = eos as usize;
                        assert!(
                            (final_bits[eos_idx / 32] >> (eos_idx & 31)) & 1 != 0,
                            "EOS should be allowed after {seq}"
                        );
                        assert!(matcher.accept_token(eos).expect("accept eos"));
                        assert!(matcher.is_terminated());
                    })
                })
                .collect();
            for handle in handles {
                handle.join().expect("parallel matcher thread panicked");
            }
        });

        // Verify `m0` is still intact at its partial prefix and can finish its own sequence.
        for tok in engine.tok_env().tokenize(r#","value":123}"#) {
            let _ = m0.compute_allowed_bitmask().expect("m0 resume mask");
            assert!(m0.accept_token(tok).expect("m0 resume accept"));
        }
        assert!(m0.accept_token(eos).expect("m0 eos"));
        assert!(m0.is_terminated());

        // Also verify `fill_batch_allowed_bitmasks_flat` across parallel cached matchers.
        let mask_words = engine.vocab_size().div_ceil(32);
        let mut batch: Vec<GrammarMatcher> = (0..4)
            .map(|_| engine.compile(&spec).expect("batch cached"))
            .collect();
        let mut dst = Vec::new();
        fill_batch_allowed_bitmasks_flat(
            &mut batch,
            &[0, 1, 2, 3],
            &[true, true, true, true],
            &mut dst,
            mask_words,
        )
        .expect("flat parallel on cached matchers");
        let row0 = &dst[..mask_words];
        for slot in 1..4 {
            assert_eq!(row0, &dst[slot * mask_words..(slot + 1) * mask_words]);
        }
    }

    #[test]
    fn prototype_cache_bounded_lru_eviction() {
        let base_engine = load_clef_engine();

        // 1. Exact LRU eviction order with small capacity = 3.
        let small = base_engine.with_cache_capacity(3);
        let g0 = GrammarSpec::Lark(r#"start: "k0""#.to_string());
        let g1 = GrammarSpec::Lark(r#"start: "k1""#.to_string());
        let g2 = GrammarSpec::Lark(r#"start: "k2""#.to_string());
        let g3 = GrammarSpec::Lark(r#"start: "k3""#.to_string());

        let _ = small.compile(&g0).expect("g0 miss");
        let _ = small.compile(&g1).expect("g1 miss");
        let _ = small.compile(&g2).expect("g2 miss");
        // Touch g0 so g1 becomes the least recently used entry.
        let _ = small.compile(&g0).expect("g0 hit");
        assert_eq!(small.cache_stats(), (3, 1, 3));

        // Inserting g3 must evict g1 (LRU), keeping g0, g2, g3.
        let _ = small.compile(&g3).expect("g3 miss");
        assert_eq!(small.cache_stats(), (3, 1, 4));

        // g0 and g2 should still hit; g1 should miss (evicted).
        let _ = small.compile(&g0).expect("g0 still cached");
        let _ = small.compile(&g2).expect("g2 still cached");
        assert_eq!(small.cache_stats(), (3, 3, 4));
        let _ = small.compile(&g1).expect("g1 evicted -> miss");
        assert_eq!(small.cache_stats(), (3, 3, 5));

        // 2. Bounded capacity with default 256 limit using fast GroundedText grammars.
        let default_engine = base_engine.with_cache_capacity(DEFAULT_GRAMMAR_CACHE_CAPACITY);
        let total = DEFAULT_GRAMMAR_CACHE_CAPACITY + 24;
        for i in 0..total {
            let spec = GrammarSpec::GroundedText {
                source: format!("doc-{i}"),
                normalized_source: None,
                nullable: false,
            };
            let _ = default_engine.compile(&spec).expect("compile grounded");
        }
        let (len, hits, misses) = default_engine.cache_stats();
        assert_eq!(len, DEFAULT_GRAMMAR_CACHE_CAPACITY);
        assert_eq!(hits, 0);
        assert_eq!(misses, total);

        // Most recently inserted entry hits cleanly.
        let latest = GrammarSpec::GroundedText {
            source: format!("doc-{}", total - 1),
            normalized_source: None,
            nullable: false,
        };
        assert!(run_sequence(
            &default_engine,
            &latest,
            &format!("\"doc-{}\"", total - 1)
        ));
        let (len2, hits2, _) = default_engine.cache_stats();
        assert_eq!(len2, DEFAULT_GRAMMAR_CACHE_CAPACITY);
        assert_eq!(hits2, 1);
    }

    #[test]
    fn defs_named_properties_preserves_inner_property_order_in_cache() {
        let engine = load_clef_engine();

        // Definition literally named `"properties"` referenced via `#/$defs/properties`,
        // with opposite inner `properties` key orders (`a, b` vs `b, a`).
        let schema_ab = json!({
            "$defs": {
                "properties": {
                    "type": "object",
                    "properties": {
                        "a": { "type": "string" },
                        "b": { "type": "number" }
                    },
                    "required": ["a", "b"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/properties"
        });
        let schema_ba = json!({
            "$defs": {
                "properties": {
                    "type": "object",
                    "properties": {
                        "b": { "type": "number" },
                        "a": { "type": "string" }
                    },
                    "required": ["a", "b"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/properties"
        });

        // Distinct canonical cache keys!
        assert_ne!(
            canonical_json_schema_key(&schema_ab),
            canonical_json_schema_key(&schema_ba)
        );

        let spec_ab = GrammarSpec::JsonSchema(schema_ab);
        let spec_ba = GrammarSpec::JsonSchema(schema_ba);

        // Compile & verify `schema_ab` enforces `a` before `b`.
        assert!(run_sequence(&engine, &spec_ab, r#"{"a":"hi","b":1}"#));
        assert!(!run_sequence(&engine, &spec_ab, r#"{"b":1,"a":"hi"}"#));

        let (len_after_ab, _, misses_after_ab) = engine.cache_stats();

        // Compile & verify `schema_ba` misses cache and enforces `b` before `a`.
        assert!(run_sequence(&engine, &spec_ba, r#"{"b":1,"a":"hi"}"#));
        assert!(!run_sequence(&engine, &spec_ba, r#"{"a":"hi","b":1}"#));

        let (len_after_ba, _, misses_after_ba) = engine.cache_stats();
        assert_eq!(len_after_ba, len_after_ab + 1);
        assert_eq!(misses_after_ba, misses_after_ab + 1);
    }

    #[test]
    fn allof_and_properties_keyword_order_do_not_collide_in_cache() {
        let engine = load_clef_engine();
        let fresh_engine = engine.with_cache_capacity(0);

        // `properties` before `allOf` vs `allOf` before `properties`:
        // under `serde_json/preserve_order`, llguidance resolves these in keyword order.
        let schema_props_first = json!({
            "type": "object",
            "properties": {
                "a": { "type": "string" }
            },
            "allOf": [{
                "properties": {
                    "b": { "type": "number" }
                }
            }],
            "required": ["a", "b"]
        });
        let schema_allof_first = json!({
            "type": "object",
            "allOf": [{
                "properties": {
                    "b": { "type": "number" }
                }
            }],
            "properties": {
                "a": { "type": "string" }
            },
            "required": ["a", "b"]
        });

        assert_ne!(
            canonical_json_schema_key(&schema_props_first),
            canonical_json_schema_key(&schema_allof_first)
        );

        let spec_pf = GrammarSpec::JsonSchema(schema_props_first);
        let spec_af = GrammarSpec::JsonSchema(schema_allof_first);

        // Warm cache with `spec_pf`, then verify `spec_af` misses cache and matches fresh masks.
        let mut m_pf_cached = engine.compile(&spec_pf).expect("compile pf cached");
        let mut m_pf_fresh = fresh_engine.compile(&spec_pf).expect("compile pf fresh");
        let (len_after_pf, _, misses_after_pf) = engine.cache_stats();

        let mut m_af_cached = engine.compile(&spec_af).expect("compile af cached");
        let mut m_af_fresh = fresh_engine.compile(&spec_af).expect("compile af fresh");
        let (len_after_af, _, misses_after_af) = engine.cache_stats();

        assert_eq!(len_after_af, len_after_pf + 1);
        assert_eq!(misses_after_af, misses_after_pf + 1);

        // Verify token masks from cached matchers match fresh compilation step-by-step.
        for (sample, cached, fresh) in [
            (r#"{"a":"x","b":1}"#, &mut m_pf_cached, &mut m_pf_fresh),
            (r#"{"b":1,"a":"x"}"#, &mut m_af_cached, &mut m_af_fresh),
        ] {
            for tok in engine.tok_env().tokenize(sample) {
                let bits_cached = cached.compute_allowed_bitmask().expect("cached bits");
                let bits_fresh = fresh.compute_allowed_bitmask().expect("fresh bits");
                assert_eq!(bits_cached, bits_fresh);
                let acc_cached = cached.accept_token(tok).expect("cached accept");
                let acc_fresh = fresh.accept_token(tok).expect("fresh accept");
                assert_eq!(acc_cached, acc_fresh);
                if !acc_cached {
                    break;
                }
            }
        }
    }
}
