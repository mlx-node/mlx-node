use crate::array::MxArray;
use crate::transformer::rotating_kv_cache::{RotatingKVCacheSnapshot, RotatingKVCacheState};
use crate::transformer::{KVCache, RotatingKVCache};
use napi::bindgen_prelude::*;

/// Internal cache type discriminant.
enum CacheType {
    Global(KVCache),
    Sliding(RotatingKVCache),
}

/// Per-layer cache for hybrid global + sliding-window decoder layers
/// (Gemma4, Muse-Glimmer, and sliding speculative drafters).
///
/// Global (full attention) layers use KVCache.
/// Sliding (local attention) layers use RotatingKVCache with window size.
///
/// Includes a K/V stash for correct KV sharing. During prefill, the
/// RotatingKVCache returns the FULL untrimmed sequence for attention but stores
/// only the trimmed window internally. The stash captures the returned K/V so
/// that shared layers receive the same context the anchor attention actually used.
pub struct HybridLayerCache {
    inner: CacheType,
    /// Stashed K/V from the last `update_and_fetch_stash` call.
    /// During prefill this is the FULL untrimmed sequence (even if the cache
    /// stores only a sliding window). During decode this is the current
    /// window/full state. Used by KV sharing to get the K/V the anchor
    /// attention actually used.
    stashed_kv: Option<(MxArray, MxArray)>,
}

impl HybridLayerCache {
    pub fn new_global() -> Self {
        HybridLayerCache {
            inner: CacheType::Global(KVCache::new()),
            stashed_kv: None,
        }
    }

    pub fn new_sliding(window_size: i32) -> Self {
        HybridLayerCache {
            inner: CacheType::Sliding(RotatingKVCache::new(window_size, None)),
            stashed_kv: None,
        }
    }

    /// Get the current offset (number of tokens cached).
    pub fn get_offset(&self) -> i32 {
        match &self.inner {
            CacheType::Global(c) => c.get_offset(),
            CacheType::Sliding(c) => c.get_offset(),
        }
    }

    /// Returns true when this layer owns a sliding rotating cache.
    pub fn is_sliding(&self) -> bool {
        matches!(self.inner, CacheType::Sliding(_))
    }

    /// Return logical state for a sliding cache.
    ///
    /// Global layers return `None` so callers can iterate over all decoder
    /// layers without separately checking the layer kind.
    pub fn sliding_state(&self) -> Result<Option<RotatingKVCacheState>> {
        match &self.inner {
            CacheType::Global(_) => Ok(None),
            CacheType::Sliding(c) => Ok(Some(c.state()?)),
        }
    }

    /// Check that a sliding cache is initialized and aligned to `offset`.
    pub fn sliding_offset_matches(&self, offset: i32) -> Result<bool> {
        match &self.inner {
            CacheType::Global(_) => Ok(false),
            CacheType::Sliding(c) => {
                let state = c.state()?;
                Ok(state.initialized && state.offset == offset)
            }
        }
    }

    /// Snapshot a sliding cache's ordered K/V tail.
    ///
    /// Global layers and empty sliding caches return `None`.
    pub fn snapshot_sliding(&self) -> Result<Option<RotatingKVCacheSnapshot>> {
        match &self.inner {
            CacheType::Global(_) => Ok(None),
            CacheType::Sliding(c) => c.snapshot(),
        }
    }

    /// Restore a sliding cache from an ordered K/V tail snapshot.
    ///
    /// This intentionally errors on global layers to prevent accidentally
    /// loading sliding-window state into a full-attention cache.
    pub fn restore_sliding_snapshot(&mut self, snapshot: &RotatingKVCacheSnapshot) -> Result<()> {
        match &mut self.inner {
            CacheType::Global(_) => Err(Error::new(
                Status::InvalidArg,
                "cannot restore a sliding snapshot into a hybrid global cache",
            )),
            CacheType::Sliding(c) => {
                c.restore_snapshot(snapshot)?;
                self.stashed_kv = None;
                Ok(())
            }
        }
    }

    /// Get the current cached K/V as (keys, values).
    ///
    /// Returns the valid portion of the cache (sliced to current offset).
    /// For KVCache: returns keys/values sliced to [0..offset].
    /// For RotatingKVCache: returns the current window contents.
    ///
    /// **Note**: For sliding caches after a long prefill this returns the
    /// TRIMMED window, not the full sequence. Use `take_stashed_kv` when you
    /// need the K/V the anchor attention actually used.
    ///
    /// Returns None if the cache is empty.
    pub fn get_cached_kv(&self) -> Option<(MxArray, MxArray)> {
        match &self.inner {
            CacheType::Global(c) => {
                let offset = c.get_offset();
                if offset == 0 {
                    return None;
                }
                let keys = c.keys_ref()?;
                let values = c.values_ref()?;
                // Slice to valid portion [0..offset]
                let keys = keys.slice_axis(2, 0, offset as i64).ok()?;
                let values = values.slice_axis(2, 0, offset as i64).ok()?;
                Some((keys, values))
            }
            CacheType::Sliding(c) => c.fetch_current_kv(),
        }
    }

    /// Update the cache and stash the returned K/V.
    ///
    /// Delegates to the inner cache's `update_and_fetch`, then stashes the
    /// returned K/V pair. Returns the same K/V that was stashed.
    ///
    /// During prefill of a long prompt, the RotatingKVCache returns the FULL
    /// untrimmed sequence for attention while storing only the trimmed window.
    /// The stash captures the full sequence so shared layers get proper context.
    pub fn update_and_fetch_stash(
        &mut self,
        keys: &MxArray,
        values: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let (k, v) = match &mut self.inner {
            CacheType::Global(kvc) => kvc.update_and_fetch(keys, values)?,
            CacheType::Sliding(rkvc) => rkvc
                .update_and_fetch(keys, values)
                .map(|kv| (kv[0].clone(), kv[1].clone()))?,
        };
        self.stashed_kv = Some((k.clone(), v.clone()));
        Ok((k, v))
    }

    /// Update the cache and return K/V without stashing.
    /// Use this when KV sharing is disabled (`num_kv_shared_layers=0`).
    pub fn update_and_fetch(
        &mut self,
        keys: &MxArray,
        values: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        match &mut self.inner {
            CacheType::Global(kvc) => kvc.update_and_fetch(keys, values),
            CacheType::Sliding(rkvc) => rkvc
                .update_and_fetch(keys, values)
                .map(|kv| (kv[0].clone(), kv[1].clone())),
        }
    }

    /// Take the stashed K/V, clearing the stash.
    ///
    /// Returns the K/V that was saved by the last `update_and_fetch_stash`
    /// call. Returns None if the stash is empty (already taken or never
    /// populated).
    pub fn take_stashed_kv(&mut self) -> Option<(MxArray, MxArray)> {
        self.stashed_kv.take()
    }

    /// Rewind a global cache to `new_len` tokens (passthrough to
    /// `KVCache::trim`; the next append overwrites the trimmed region in
    /// place). Errors on sliding caches — a rotating window cannot be
    /// rewound by moving the offset; use the snapshot/restore rollback path.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn trim_global(&mut self, new_len: i32) -> Result<()> {
        self.trim_global_inner(new_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn trim_global(&mut self, new_len: i32) -> Result<()> {
        self.trim_global_inner(new_len)
    }

    fn trim_global_inner(&mut self, new_len: i32) -> Result<()> {
        match &mut self.inner {
            CacheType::Global(c) => {
                c.trim(new_len);
                self.stashed_kv = None;
                Ok(())
            }
            CacheType::Sliding(_) => Err(Error::new(
                Status::InvalidArg,
                "trim_global cannot rewind a hybrid sliding cache; use snapshot/restore rollback",
            )),
        }
    }

    /// The LAST `n` cached entries of a sliding cache in temporal order,
    /// as `(keys, values)` slices of the current window contents.
    ///
    /// After a T-token verify append on a window >= T, the last T entries
    /// are exactly the verify block's K/V. Errors on global caches and when
    /// `n` is zero or exceeds the cached token count.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn sliding_tail(&self, n: usize) -> Result<(MxArray, MxArray)> {
        self.sliding_tail_inner(n)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn sliding_tail(&self, n: usize) -> Result<(MxArray, MxArray)> {
        self.sliding_tail_inner(n)
    }

    fn sliding_tail_inner(&self, n: usize) -> Result<(MxArray, MxArray)> {
        match &self.inner {
            CacheType::Global(_) => Err(Error::new(
                Status::InvalidArg,
                "sliding_tail is only valid on a hybrid sliding cache",
            )),
            CacheType::Sliding(c) => {
                let (keys, values) = c.fetch_current_kv().ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        "sliding_tail requested on an empty hybrid sliding cache",
                    )
                })?;
                let cached = keys.shape_at(2)?;
                let n = n as i64;
                if n < 1 || n > cached {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!("sliding_tail: n={n} out of range for {cached} cached tokens"),
                    ));
                }
                Ok((
                    keys.slice_axis(2, cached - n, cached)?,
                    values.slice_axis(2, cached - n, cached)?,
                ))
            }
        }
    }

    /// Clear a sliding cache back to empty. Errors on global caches.
    fn reset_sliding(&mut self) -> Result<()> {
        match &mut self.inner {
            CacheType::Global(_) => Err(Error::new(
                Status::InvalidArg,
                "reset_sliding is only valid on a hybrid sliding cache",
            )),
            CacheType::Sliding(c) => {
                c.reset();
                self.stashed_kv = None;
                Ok(())
            }
        }
    }

    /// Collect references to the raw internal K/V arrays for eval between
    /// chunked prefill steps. Matches Qwen3.5's `collect_arrays` pattern.
    pub fn collect_cache_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        match &self.inner {
            CacheType::Global(c) => {
                if let Some(k) = c.keys_ref() {
                    out.push(k);
                }
                if let Some(v) = c.values_ref() {
                    out.push(v);
                }
            }
            CacheType::Sliding(c) => {
                if let Some(k) = c.keys_ref() {
                    out.push(k);
                }
                if let Some(v) = c.values_ref() {
                    out.push(v);
                }
            }
        }
    }
}

mod verify_rollback {
    use super::*;

    /// Cache state captured before a speculative verify forward, used by
    /// [`commit_after_verify`] to roll every cache back to the kept prefix when
    /// the target accepts only part of the verified block.
    pub struct HybridVerifyRollback {
        /// Per-cache sliding snapshots, index-aligned with the caches slice.
        /// `None` for global layers and for sliding caches that were empty.
        snapshots: Vec<Option<RotatingKVCacheSnapshot>>,
        /// Per-cache offsets before the verify forward.
        start_offsets: Vec<i32>,
        /// Caller-declared KV-shared slots, index-aligned with the caches slice.
        /// A shared layer reads its anchor's cache; its own vec entry is never
        /// written by a forward pass and must not move across a verify.
        shared_slots: Vec<bool>,
        /// Tokens the verify forward appends to every ACTIVE (non-shared) cache.
        total_written: usize,
    }

    /// Snapshot every cache before a verify forward that will append
    /// `total_to_write` tokens.
    ///
    /// `shared_slots` must mark exactly the cache vec entries that belong to
    /// KV-shared layers. Declaring them explicitly lets commit enforce
    /// the exact-advance invariant on every active cache instead of inferring
    /// activity from offsets.
    ///
    /// Global caches need no snapshot (rollback is a `trim`); sliding caches
    /// snapshot their ordered window tail. Errors when a sliding window is
    /// smaller than the verify block, because the block tail could then not be
    /// recovered for a partial-keep rollback.
    pub fn snapshot_before_verify(
        caches: &[HybridLayerCache],
        total_to_write: usize,
        shared_slots: &[bool],
    ) -> Result<HybridVerifyRollback> {
        if total_to_write == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "snapshot_before_verify: total_to_write must be at least 1",
            ));
        }
        if shared_slots.len() != caches.len() {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "snapshot_before_verify: {} caches but shared_slots covers {}",
                    caches.len(),
                    shared_slots.len()
                ),
            ));
        }
        let mut snapshots = Vec::with_capacity(caches.len());
        let mut start_offsets = Vec::with_capacity(caches.len());
        for (idx, cache) in caches.iter().enumerate() {
            if let Some(state) = cache.sliding_state()?
                && (state.window_size as i64) < total_to_write as i64
            {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "snapshot_before_verify: cache {idx} sliding window {} is smaller than the {total_to_write}-token verify block; its tail could not be recovered for rollback",
                        state.window_size
                    ),
                ));
            }
            start_offsets.push(cache.get_offset());
            snapshots.push(cache.snapshot_sliding()?);
        }
        Ok(HybridVerifyRollback {
            snapshots,
            start_offsets,
            shared_slots: shared_slots.to_vec(),
            total_written: total_to_write,
        })
    }

    /// Commit the first `keep` tokens of a verify block and roll back the rest.
    ///
    /// Preconditions: `rb` was taken right before the verify forward, and the
    /// verify forward appended `rb.total_written` tokens to every ACTIVE cache.
    /// EVERY commit (including full keep) validates the whole vec against the
    /// declared `shared_slots`: an active cache must sit at exactly
    /// `start + total_written` and a shared slot must not have moved, else a
    /// hard error — a routing bug that leaves an owner cache unwritten can
    /// never be silently committed. Validation runs over the full vec before
    /// any cache is mutated, so a failed commit leaves all caches untouched.
    ///
    /// * `keep == total_written`: validated no-op — the appended block is kept.
    /// * `keep < total_written`: global caches trim to `start + keep`; sliding
    ///   caches slice the block tail, restore the pre-verify snapshot, then
    ///   re-append the first `keep` tail rows through the normal update path,
    ///   leaving state identical to a cache that only ever saw the kept prefix.
    ///   `keep == 0` discards the block entirely. Shared slots are untouched,
    ///   so each physical cache is touched exactly once.
    pub fn commit_after_verify(
        caches: &mut [HybridLayerCache],
        rb: &HybridVerifyRollback,
        keep: usize,
    ) -> Result<()> {
        if caches.len() != rb.snapshots.len() {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "commit_after_verify: {} caches but rollback snapshot covers {}",
                    caches.len(),
                    rb.snapshots.len()
                ),
            ));
        }
        if keep > rb.total_written {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "commit_after_verify: keep={keep} exceeds the {}-token verify block",
                    rb.total_written
                ),
            ));
        }

        for (idx, cache) in caches.iter().enumerate() {
            let start = rb.start_offsets[idx];
            let current = cache.get_offset();
            if rb.shared_slots[idx] {
                if current != start {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "commit_after_verify: cache {idx} is a KV-shared slot but moved from offset {start} to {current}; shared slots are never written by a verify forward"
                        ),
                    ));
                }
            } else {
                let expected = start + rb.total_written as i32;
                if current != expected {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "commit_after_verify: active cache {idx} is at offset {current}, expected {expected} (start {start} + {}-token verify block)",
                            rb.total_written
                        ),
                    ));
                }
            }
        }

        if keep == rb.total_written {
            return Ok(());
        }

        for (idx, (cache, (snapshot, &start))) in caches
            .iter_mut()
            .zip(rb.snapshots.iter().zip(rb.start_offsets.iter()))
            .enumerate()
        {
            if rb.shared_slots[idx] {
                continue;
            }

            if cache.is_sliding() {
                let (tail_keys, tail_values) = cache.sliding_tail(rb.total_written)?;
                match snapshot {
                    Some(snapshot) => cache.restore_sliding_snapshot(snapshot)?,
                    // The sliding cache was empty before the verify forward;
                    // rolling back means clearing it entirely.
                    None => cache.reset_sliding()?,
                }
                if keep > 0 {
                    let kept_keys = tail_keys.slice_axis(2, 0, keep as i64)?;
                    let kept_values = tail_values.slice_axis(2, 0, keep as i64)?;
                    cache.update_and_fetch(&kept_keys, &kept_values)?;
                }
            } else {
                cache.trim_global(start + keep as i32)?;
            }
        }
        Ok(())
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use verify_rollback::{
    HybridVerifyRollback, commit_after_verify, snapshot_before_verify,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use verify_rollback::{HybridVerifyRollback, commit_after_verify, snapshot_before_verify};
