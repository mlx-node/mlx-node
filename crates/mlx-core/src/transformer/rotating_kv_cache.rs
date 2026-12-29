use crate::array::MxArray;
use napi::bindgen_prelude::*;

/// Rotating Key-Value cache with fixed maximum size (internal).
///
/// Once the cache reaches `max_size`, old entries are evicted (except for `keep` tokens).
/// Used internally by transformer models for long context generation.
pub struct RotatingKVCache {
    keys: Option<MxArray>,
    values: Option<MxArray>,
    offset: i32,
    max_size: i32,
    keep: i32,
    idx: i32,
}

/// Cheap snapshot of a [`RotatingKVCache`] valid K/V tail.
///
/// `keys` and `values` are MLX arrays in temporal attention order. Cloning this
/// struct clones array handles; it does not read K/V data back to the host.
#[derive(Clone)]
pub struct RotatingKVCacheSnapshot {
    pub keys: MxArray,
    pub values: MxArray,
    /// Total number of tokens processed by the cache when snapshotted.
    pub offset: i32,
    /// Sliding window size used by the source cache.
    pub max_size: i32,
    /// Number of leading tokens preserved by the source cache.
    pub keep: i32,
    /// Number of valid cached tokens stored in `keys`/`values`.
    pub cached_tokens: i32,
}

/// Lightweight logical state for validating a rotating cache without reading
/// tensor contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotatingKVCacheState {
    pub offset: i32,
    pub window_size: i32,
    pub keep: i32,
    pub idx: i32,
    pub cached_tokens: i32,
    pub initialized: bool,
}

impl RotatingKVCache {
    /// Creates a new rotating KV cache.
    pub fn new(max_size: i32, keep: Option<i32>) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            max_size,
            keep: keep.unwrap_or(0),
            idx: 0,
        }
    }

    pub fn keys_ref(&self) -> Option<&MxArray> {
        self.keys.as_ref()
    }

    pub fn values_ref(&self) -> Option<&MxArray> {
        self.values.as_ref()
    }

    fn validate_config(max_size: i32, keep: i32) -> Result<()> {
        if max_size <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("RotatingKVCache max_size must be positive, got {max_size}"),
            ));
        }
        if keep < 0 || keep > max_size {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "RotatingKVCache keep must be in [0, max_size], got keep={keep} max_size={max_size}"
                ),
            ));
        }
        Ok(())
    }

    fn expected_cached_tokens(offset: i32, max_size: i32) -> Result<i32> {
        if offset < 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("RotatingKVCache offset must be non-negative, got {offset}"),
            ));
        }
        if offset == 0 {
            Ok(0)
        } else {
            Ok(std::cmp::min(offset, max_size))
        }
    }

    /// Helper: Trim cache by removing middle section
    fn trim(&self, trim_size: i32, v: &MxArray, append: Option<&MxArray>) -> Result<MxArray> {
        let mut to_cat: Vec<MxArray> = Vec::new();
        let v_shape = v.shape()?;

        if trim_size > 0 {
            let starts = vec![0, 0, 0, 0];
            let stops = vec![v_shape[0], v_shape[1], self.keep as i64, v_shape[3]];
            let keep_start = v.slice(&starts, &stops)?;
            to_cat.push(keep_start);

            let starts = vec![0, 0, (trim_size + self.keep) as i64, 0];
            let stops = vec![v_shape[0], v_shape[1], v_shape[2], v_shape[3]];
            let keep_end = v.slice(&starts, &stops)?;
            to_cat.push(keep_end);
        } else {
            to_cat.push(v.clone());
        }

        if let Some(append_arr) = append {
            to_cat.push(append_arr.clone());
        }

        let refs: Vec<&MxArray> = to_cat.iter().collect();
        MxArray::concatenate_many(refs, Some(2))
    }

    /// Select the bounded K/V tail that should remain stored after a
    /// multi-token append. The attention view may be larger than `max_size`
    /// (`previous_window + current_chunk`), but the rotating cache storage
    /// itself must stay within `max_size`.
    fn bounded_storage_from_attention_view(&self, attention: &MxArray) -> Result<MxArray> {
        let shape = attention.shape()?;
        let total_len = shape[2] as i32;
        if total_len <= self.max_size {
            return Ok(attention.clone());
        }

        if self.keep > 0 {
            let keep_len = self.keep.min(self.max_size);
            let tail_len = self.max_size - keep_len;
            let keep = attention.slice_axis(2, 0, keep_len as i64)?;
            if tail_len == 0 {
                return Ok(keep);
            }
            let tail_start = (total_len - tail_len) as i64;
            let tail = attention.slice_axis(2, tail_start, total_len as i64)?;
            MxArray::concatenate(&keep, &tail, 2)
        } else {
            let start = (total_len - self.max_size) as i64;
            attention.slice_axis(2, start, total_len as i64)
        }
    }

    /// Helper: Rearrange cache into temporal order
    fn temporal_order(&self, v: &MxArray) -> Result<MxArray> {
        let v_shape = v.shape()?;
        let cache_len = v_shape[2] as i32;

        if self.idx == cache_len {
            Ok(v.clone())
        } else if self.idx < self.offset {
            let starts = vec![0, 0, 0, 0];
            let stops = vec![v_shape[0], v_shape[1], self.keep as i64, v_shape[3]];
            let keep_section = v.slice(&starts, &stops)?;

            let starts = vec![0, 0, self.idx as i64, 0];
            let stops = vec![v_shape[0], v_shape[1], v_shape[2], v_shape[3]];
            let tail = v.slice(&starts, &stops)?;

            if self.keep < self.idx {
                let starts = vec![0, 0, self.keep as i64, 0];
                let stops = vec![v_shape[0], v_shape[1], self.idx as i64, v_shape[3]];
                let middle = v.slice(&starts, &stops)?;
                MxArray::concatenate_many(vec![&keep_section, &tail, &middle], Some(2))
            } else {
                MxArray::concatenate(&keep_section, &tail, 2)
            }
        } else {
            let starts = [0, 0, 0, 0];
            let stops = [v_shape[0], v_shape[1], self.idx as i64, v_shape[3]];
            v.slice(&starts, &stops)
        }
    }

    /// Update with concatenation (multi-token updates)
    fn update_concat(&mut self, keys: &MxArray, values: &MxArray) -> Result<Vec<MxArray>> {
        let seq_len = keys.shape_at(2)? as i32;

        if self.keys.is_none() {
            // If initial sequence exceeds max_size, trim to keep only the tail
            let (stored_keys, stored_values, stored_idx) = if seq_len > self.max_size {
                if self.keep > 0 {
                    // Preserve first `keep` tokens + last `max_size - keep` tokens.
                    let kept_keys = keys.slice_axis(2, 0, self.keep as i64)?;
                    let kept_values = values.slice_axis(2, 0, self.keep as i64)?;
                    let tail_len = self.max_size - self.keep;
                    let tail_start = (seq_len - tail_len) as i64;
                    let tail_keys = keys.slice_axis(2, tail_start, seq_len as i64)?;
                    let tail_values = values.slice_axis(2, tail_start, seq_len as i64)?;
                    let trimmed_keys = MxArray::concatenate(&kept_keys, &tail_keys, 2)?;
                    let trimmed_values = MxArray::concatenate(&kept_values, &tail_values, 2)?;
                    (trimmed_keys, trimmed_values, self.max_size)
                } else {
                    let start = (seq_len - self.max_size) as i64;
                    let trimmed_keys = keys.slice_axis(2, start, seq_len as i64)?;
                    let trimmed_values = values.slice_axis(2, start, seq_len as i64)?;
                    (trimmed_keys, trimmed_values, self.max_size)
                }
            } else {
                (keys.clone(), values.clone(), seq_len)
            };

            self.keys = Some(stored_keys);
            self.values = Some(stored_values);
            self.offset = seq_len; // offset tracks TOTAL tokens seen, not stored
            self.idx = stored_idx;

            // Return the FULL (untrimmed) keys/values for prefill attention.
            // The caller needs to attend over the complete sequence during prefill,
            // even though only the window is stored internally.
            return Ok(vec![keys.clone(), values.clone()]);
        }

        let ordered_keys = self.temporal_order(self.keys.as_ref().ok_or_else(|| {
            Error::new(Status::InvalidArg, "Keys not existing on rotating kv cache")
        })?)?;
        let ordered_values = self.temporal_order(self.values.as_ref().ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "Values not existing on rotating kv cache",
            )
        })?)?;

        // For multi-token prefill, attention must see the previous sliding
        // window plus the entire current chunk. Store the trimmed rotating
        // window below, but return the untrimmed attention view just like the
        // empty-cache branch does for an over-window initial prefill.
        let attention_keys = MxArray::concatenate(&ordered_keys, keys, 2)?;
        let attention_values = MxArray::concatenate(&ordered_values, values, 2)?;

        let new_keys = self.bounded_storage_from_attention_view(&attention_keys)?;
        let new_values = self.bounded_storage_from_attention_view(&attention_values)?;
        let new_idx = new_keys.shape_at(2)? as i32;

        self.keys = Some(new_keys);
        self.values = Some(new_values);
        self.offset += seq_len;
        self.idx = new_idx;

        Ok(vec![attention_keys, attention_values])
    }

    /// Update in-place (single-token updates)
    fn update_in_place(&mut self, keys: &MxArray, values: &MxArray) -> Result<Vec<MxArray>> {
        let batch_size = keys.shape_at(0)? as i32;
        let n_kv_heads = keys.shape_at(1)? as i32;
        let seq_len = keys.shape_at(2)? as i32;
        let k_head_dim = keys.shape_at(3)? as i32;
        let v_head_dim = values.shape_at(3)? as i32;

        let prev = self.offset;
        let mut next_idx = self.idx;

        let needs_grow = if let Some(existing_keys) = &self.keys {
            let cache_size = existing_keys.shape_at(2)? as i32;
            prev >= cache_size && cache_size < self.max_size
        } else {
            true
        };

        // Stage allocation/growth, optional trimming, and handle cloning into
        // local `(next_k, next_v, next_idx)` without mutating `self`. A failure
        // in either K or V update (including on an empty cache) leaves
        // `self.keys`, `self.values`, `self.offset`, and `self.idx` untouched.
        let (mut next_k, mut next_v, mut fresh_handles) = if needs_grow {
            let new_size = std::cmp::min(256, self.max_size - prev);
            let k_shape = [
                batch_size as i64,
                n_kv_heads as i64,
                new_size as i64,
                k_head_dim as i64,
            ];
            let v_shape = [
                batch_size as i64,
                n_kv_heads as i64,
                new_size as i64,
                v_head_dim as i64,
            ];

            let new_k = MxArray::zeros(&k_shape, Some(keys.dtype()?))?;
            let new_v = MxArray::zeros(&v_shape, Some(values.dtype()?))?;

            let (grown_k, grown_v) = if let Some(existing_keys) = &self.keys {
                let existing_values = self.values.as_ref().ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        "Values not existing on rotating kv cache",
                    )
                })?;
                (
                    MxArray::concatenate(existing_keys, &new_k, 2)?,
                    MxArray::concatenate(existing_values, &new_v, 2)?,
                )
            } else {
                (new_k, new_v)
            };
            next_idx = prev;
            (grown_k, grown_v, true)
        } else {
            let (Some(existing_keys), Some(existing_values)) = (&self.keys, &self.values) else {
                return Err(Error::new(
                    Status::InvalidArg,
                    "Keys or values missing on rotating kv cache",
                ));
            };
            (existing_keys.clone(), existing_values.clone(), false)
        };

        let current_cache_size = next_k.shape_at(2)? as i32;
        let trim_size = current_cache_size - self.max_size;
        if trim_size > 0 {
            next_k = self.trim(trim_size, &next_k, None)?;
            next_v = self.trim(trim_size, &next_v, None)?;
            next_idx = self.max_size;
            fresh_handles = true;
        }

        let start = if next_idx == self.max_size {
            self.keep
        } else {
            next_idx
        };
        let end = start + seq_len;

        if !fresh_handles {
            next_k = MxArray::from_handle(
                unsafe { mlx_sys::mlx_array_clone_handle(next_k.as_raw_ptr()) },
                "rotating_kv_cache_slice_assign_clone_k",
            )?;
            next_v = MxArray::from_handle(
                unsafe { mlx_sys::mlx_array_clone_handle(next_v.as_raw_ptr()) },
                "rotating_kv_cache_slice_assign_clone_v",
            )?;
        }

        next_k.slice_assign_axis_inplace(2, start as i64, end as i64, keys)?;
        next_v.slice_assign_axis_inplace(2, start as i64, end as i64, values)?;

        let new_offset = prev + seq_len;
        let result = if new_offset < self.max_size {
            let keys_result = next_k.slice_axis(2, 0, new_offset as i64)?;
            let values_result = next_v.slice_axis(2, 0, new_offset as i64)?;
            vec![keys_result, values_result]
        } else {
            vec![next_k.clone(), next_v.clone()]
        };

        // Publish updated buffers and cursors ONLY after BOTH K and V writes
        // (and view slicing) have succeeded.
        self.keys = Some(next_k);
        self.values = Some(next_v);
        self.offset = new_offset;
        self.idx = end;

        Ok(result)
    }

    /// Updates the cache with new keys and values.
    pub fn update_and_fetch(&mut self, keys: &MxArray, values: &MxArray) -> Result<Vec<MxArray>> {
        let seq_len = keys.shape_at(2)? as i32;
        if seq_len == 1 {
            self.update_in_place(keys, values)
        } else {
            self.update_concat(keys, values)
        }
    }

    /// Resets the cache.
    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.offset = 0;
        self.idx = 0;
    }

    /// Returns whether the cache has allocated K/V arrays.
    pub fn is_initialized(&self) -> bool {
        self.keys.is_some() && self.values.is_some()
    }

    /// Returns the current offset.
    pub fn get_offset(&self) -> i32 {
        self.offset
    }

    /// Returns the maximum cache size.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn get_max_size(&self) -> i32 {
        self.max_size
    }

    /// Returns the number of tokens to keep.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn get_keep(&self) -> i32 {
        self.keep
    }

    /// Returns the current write index.
    pub fn get_idx(&self) -> i32 {
        self.idx
    }

    /// Returns the logical number of valid cached tokens.
    ///
    /// This can be smaller than the raw backing array length after single-token
    /// growth because the backing array may be preallocated ahead of `offset`.
    pub fn get_cached_token_count(&self) -> Result<i32> {
        if !self.is_initialized() {
            return Ok(0);
        }
        Self::expected_cached_tokens(self.offset, self.max_size)
    }

    /// Returns a compact state summary suitable for offset/window validation.
    pub fn state(&self) -> Result<RotatingKVCacheState> {
        Ok(RotatingKVCacheState {
            offset: self.offset,
            window_size: self.max_size,
            keep: self.keep,
            idx: self.idx,
            cached_tokens: self.get_cached_token_count()?,
            initialized: self.is_initialized(),
        })
    }

    /// Snapshot the current valid K/V tail in temporal attention order.
    ///
    /// Returns `None` for an empty cache. The returned arrays are lazy MLX array
    /// views/concats over existing device state; no host K/V readback happens.
    pub fn snapshot(&self) -> Result<Option<RotatingKVCacheSnapshot>> {
        Self::validate_config(self.max_size, self.keep)?;
        if self.offset == 0 {
            return Ok(None);
        }

        let keys = self.keys.as_ref().ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "RotatingKVCache snapshot requested with offset but no keys",
            )
        })?;
        let values = self.values.as_ref().ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                "RotatingKVCache snapshot requested with offset but no values",
            )
        })?;

        let ordered_keys = self.temporal_order(keys)?;
        let ordered_values = self.temporal_order(values)?;
        let cached_tokens = ordered_keys.shape_at(2)? as i32;
        let value_cached_tokens = ordered_values.shape_at(2)? as i32;
        let expected_cached_tokens = Self::expected_cached_tokens(self.offset, self.max_size)?;

        if cached_tokens != value_cached_tokens {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "RotatingKVCache snapshot K/V token counts differ: keys={cached_tokens} values={value_cached_tokens}"
                ),
            ));
        }
        if cached_tokens != expected_cached_tokens {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "RotatingKVCache snapshot has {cached_tokens} cached tokens but expected {expected_cached_tokens} for offset={} max_size={}",
                    self.offset, self.max_size
                ),
            ));
        }

        // Full-range slices, not clones: `temporal_order` returns a CLONE of
        // the live storage when it is already in temporal order, and a cloned
        // `MxArray` shares the same underlying handle. The single-token
        // update path overwrites that handle's descriptor in place, which
        // would silently rewrite the snapshot. Slicing creates a new array
        // object that captures the current descriptor by value.
        let ordered_keys = ordered_keys.slice_axis(2, 0, cached_tokens as i64)?;
        let ordered_values = ordered_values.slice_axis(2, 0, cached_tokens as i64)?;

        Ok(Some(RotatingKVCacheSnapshot {
            keys: ordered_keys,
            values: ordered_values,
            offset: self.offset,
            max_size: self.max_size,
            keep: self.keep,
            cached_tokens,
        }))
    }

    /// Restore a previously snapshotted ordered K/V tail.
    ///
    /// The restored cache has the same logical `offset` as the source cache and
    /// stores the snapshot in temporal order. Setting `idx` to the cached length
    /// makes the next append observe the same attention view as a cache that had
    /// naturally processed the prefix.
    pub fn restore_snapshot(&mut self, snapshot: &RotatingKVCacheSnapshot) -> Result<()> {
        Self::validate_config(snapshot.max_size, snapshot.keep)?;
        if snapshot.max_size != self.max_size || snapshot.keep != self.keep {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "RotatingKVCache snapshot config mismatch: cache max_size={} keep={} snapshot max_size={} keep={}",
                    self.max_size, self.keep, snapshot.max_size, snapshot.keep
                ),
            ));
        }

        let keys_shape = snapshot.keys.shape()?;
        let values_shape = snapshot.values.shape()?;
        if keys_shape.len() != 4 || values_shape.len() != 4 {
            let keys_shape_vec = keys_shape.to_vec();
            let values_shape_vec = values_shape.to_vec();
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "RotatingKVCache snapshot expects 4D K/V tensors, got keys={keys_shape_vec:?} values={values_shape_vec:?}"
                ),
            ));
        }
        if keys_shape[0] != values_shape[0]
            || keys_shape[1] != values_shape[1]
            || keys_shape[2] != values_shape[2]
        {
            let keys_shape_vec = keys_shape.to_vec();
            let values_shape_vec = values_shape.to_vec();
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "RotatingKVCache snapshot K/V leading shapes differ: keys={keys_shape_vec:?} values={values_shape_vec:?}"
                ),
            ));
        }

        let cached_tokens = keys_shape[2] as i32;
        let expected_cached_tokens =
            Self::expected_cached_tokens(snapshot.offset, snapshot.max_size)?;
        if cached_tokens != snapshot.cached_tokens
            || cached_tokens != expected_cached_tokens
            || cached_tokens == 0
        {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "RotatingKVCache snapshot token count mismatch: shape_tokens={cached_tokens} snapshot_tokens={} expected={expected_cached_tokens}",
                    snapshot.cached_tokens
                ),
            ));
        }

        // Full-range slices, not clones, so the restored cache does not share
        // the snapshot's array handles: a later single-token in-place update
        // on this cache must not rewrite the snapshot (which callers may
        // restore again, e.g. checkpoint heal paths).
        self.keys = Some(snapshot.keys.slice_axis(2, 0, cached_tokens as i64)?);
        self.values = Some(snapshot.values.slice_axis(2, 0, cached_tokens as i64)?);
        self.offset = snapshot.offset;
        self.idx = cached_tokens;
        Ok(())
    }

    /// Get the current cached K/V in temporal order.
    ///
    /// Returns the valid portion of the cache rearranged into temporal order.
    /// This is useful for KV cache sharing where another layer needs to read
    /// this cache's contents without modifying it.
    ///
    /// Returns None if the cache is empty.
    pub fn fetch_current_kv(&self) -> Option<(MxArray, MxArray)> {
        if self.offset == 0 {
            return None;
        }
        let keys = self.keys.as_ref()?;
        let values = self.values.as_ref()?;
        let ordered_keys = self.temporal_order(keys).ok()?;
        let ordered_values = self.temporal_order(values).ok()?;
        Some((ordered_keys, ordered_values))
    }
}
