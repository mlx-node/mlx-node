//! Content-addressed, bounded-LRU persistent caches owned by `Qwen35Inner`
//! across Clairic extraction requests.
//!
//! Two independent tiers are maintained per loaded model instance:
//! - Vision encoder outputs (`media_features`), keyed by `image_digest`
//!   (SHA-256 of image dimensions + RGB bytes), bounded to 16 entries / 128 MiB.
//! - Shared `B=1` prefix layer snapshots (`prefix_snapshots`), keyed strictly by
//!   `(media_content_digest, prefix_tokens_hash)`, bounded to 4 entries / 512 MiB.
//!
//! Set `MLX_CLAIRIC_PERSIST_CACHE=0` to disable cross-request persistence.

use std::sync::OnceLock;

use napi::bindgen_prelude::Result;

use crate::array::MxArray;
use crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache;

/// Maximum cached vision feature entries across Clairic requests.
const MEDIA_MAX_ENTRIES: usize = 16;
/// Maximum byte budget for cached vision features (128 MiB).
const MEDIA_MAX_BYTES: usize = 128 << 20;

/// Maximum cached `B=1` prefix KV/GDN snapshots across Clairic requests.
const PREFIX_MAX_ENTRIES: usize = 4;
/// Maximum byte budget for cached `B=1` prefix snapshots (512 MiB).
const PREFIX_MAX_BYTES: usize = 512 << 20;

#[allow(dead_code)]
static PERSIST_CACHE_ENABLED: OnceLock<bool> = OnceLock::new();

#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
fn parse_persist_cache_flag(value: Option<&str>) -> bool {
    parse_persist_cache_flag_inner(value)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_persist_cache_flag(value: Option<&str>) -> bool {
    parse_persist_cache_flag_inner(value)
}

#[allow(dead_code)]
fn parse_persist_cache_flag_inner(value: Option<&str>) -> bool {
    match value {
        Some(v) => {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
        }
        None => true,
    }
}

mod prefix_snapshot_vis {
    use crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache;

    /// Cached `B=1` layer states after running a shared media or text prefix.
    #[allow(dead_code)]
    pub struct PrefixSnapshot {
        pub caches: Vec<Qwen3_5LayerCache>,
        pub cache_len: i32,
        pub next_position: i32,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use prefix_snapshot_vis::PrefixSnapshot;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use prefix_snapshot_vis::PrefixSnapshot;

mod bounded_lru_vis {
    use std::collections::VecDeque;

    struct LruEntry<K, V> {
        #[allow(dead_code)]
        key: K,
        #[allow(dead_code)]
        value: V,
        #[allow(dead_code)]
        bytes: usize,
    }

    /// Small bounded LRU cache enforcing both entry-count and byte-budget limits.
    ///
    /// Oldest entries live at the front of `entries`; most-recently-used entries
    /// live at the back.
    pub struct BoundedLru<K, V> {
        #[allow(dead_code)]
        pub(super) max_entries: usize,
        #[allow(dead_code)]
        pub(super) max_bytes: usize,
        entries: VecDeque<LruEntry<K, V>>,
        total_bytes: usize,
    }

    impl<K, V> BoundedLru<K, V> {
        pub fn new(max_entries: usize, max_bytes: usize) -> Self {
            Self {
                max_entries,
                max_bytes,
                entries: VecDeque::new(),
                total_bytes: 0,
            }
        }

        #[allow(dead_code)]
        pub fn get_by(&mut self, matches: impl Fn(&K) -> bool) -> Option<&V> {
            let pos = self.entries.iter().position(|entry| matches(&entry.key))?;
            if pos + 1 != self.entries.len()
                && let Some(entry) = self.entries.remove(pos)
            {
                self.entries.push_back(entry);
            }
            self.entries.back().map(|entry| &entry.value)
        }

        #[allow(dead_code)]
        pub fn insert(&mut self, key: K, value: V, bytes: usize) -> Option<V>
        where
            K: PartialEq,
        {
            if self.max_entries == 0 || bytes > self.max_bytes {
                return Some(value);
            }
            if let Some(pos) = self.entries.iter().position(|entry| entry.key == key)
                && let Some(old) = self.entries.remove(pos)
            {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            }
            while (self.entries.len() >= self.max_entries
                || bytes > self.max_bytes.saturating_sub(self.total_bytes))
                && let Some(oldest) = self.entries.pop_front()
            {
                self.total_bytes = self.total_bytes.saturating_sub(oldest.bytes);
            }
            self.total_bytes = self.total_bytes.saturating_add(bytes);
            self.entries.push_back(LruEntry { key, value, bytes });
            None
        }

        #[allow(dead_code)]
        pub fn evict_oldest(&mut self) -> bool {
            if let Some(oldest) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(oldest.bytes);
                true
            } else {
                false
            }
        }

        pub fn clear(&mut self) {
            self.entries.clear();
            self.total_bytes = 0;
        }

        #[cfg(any(test, feature = "test-hooks"))]
        #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
        pub fn len(&self) -> usize {
            self.entries.len()
        }

        #[cfg(any(test, feature = "test-hooks"))]
        #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
        pub fn is_empty(&self) -> bool {
            self.entries.is_empty()
        }

        #[cfg(any(test, feature = "test-hooks"))]
        #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
        pub fn total_bytes(&self) -> usize {
            self.total_bytes
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
use bounded_lru_vis::BoundedLru;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use bounded_lru_vis::BoundedLru;

#[cfg(not(feature = "test-hooks"))]
fn retained_array_bytes(arr: &MxArray) -> usize {
    retained_array_bytes_inner(arr)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn retained_array_bytes(arr: &MxArray) -> usize {
    retained_array_bytes_inner(arr)
}

fn retained_array_bytes_inner(arr: &MxArray) -> usize {
    arr.nbytes().max(arr.backing_buffer_bytes())
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn array_backing_buffer_bytes(arr: &MxArray) -> usize {
    arr.backing_buffer_bytes()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn array_is_oversized_view(arr: &MxArray) -> bool {
    arr.is_oversized_view()
}

#[allow(dead_code)]
fn estimate_prefix_bytes(snapshot: &PrefixSnapshot) -> usize {
    let mut arrays: Vec<&MxArray> = Vec::with_capacity(snapshot.caches.len().saturating_mul(2));
    for layer in &snapshot.caches {
        layer.collect_arrays(&mut arrays);
    }
    arrays
        .into_iter()
        .fold(0usize, |acc, arr| acc.saturating_add(arr.nbytes()))
}

#[cfg(not(feature = "test-hooks"))]
fn estimate_retained_prefix_bytes(snapshot: &PrefixSnapshot) -> usize {
    estimate_retained_prefix_bytes_inner(snapshot)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn estimate_retained_prefix_bytes(snapshot: &PrefixSnapshot) -> usize {
    estimate_retained_prefix_bytes_inner(snapshot)
}

fn estimate_retained_prefix_bytes_inner(snapshot: &PrefixSnapshot) -> usize {
    let mut arrays: Vec<&MxArray> = Vec::with_capacity(snapshot.caches.len().saturating_mul(2));
    for layer in &snapshot.caches {
        layer.collect_arrays(&mut arrays);
    }
    arrays.into_iter().fold(0usize, |acc, arr| {
        acc.saturating_add(retained_array_bytes(arr))
    })
}

enum DetachTarget {
    Linear { layer: usize, slot: usize },
    FullKeys { layer: usize },
    FullValues { layer: usize },
}

fn detach_array_if_view(arr: &MxArray, force_copy: bool) -> Result<Option<MxArray>> {
    let has_storage = arr.nbytes() > 0 || arr.backing_buffer_bytes() > 0;
    if (force_copy && has_storage) || arr.is_oversized_view() {
        Ok(Some(arr.deep_copy()?))
    } else {
        Ok(None)
    }
}

/// Materialize independent tightly-sized copies for any array in `snapshot`
/// that may pin a larger backing allocation (such as GDN `conv_state` split
/// views over `[1, T + 3, conv_dim]` `conv_input` buffers or zero-offset prefix
/// slices), then evaluate all detached buffers together before swapping them
/// into `snapshot` so parent allocations are released immediately and
/// `snapshot` remains untouched on error.
fn detach_snapshot_views(snapshot: &mut PrefixSnapshot) -> Result<()> {
    // Ensure any lazy arrays are materialized before inspecting backing buffers.
    // In production `compute_prefix_snapshot` already runs `eval_caches_only()`,
    // so `unready` is empty.
    {
        let mut arrays: Vec<&MxArray> = Vec::with_capacity(snapshot.caches.len().saturating_mul(2));
        for layer in &snapshot.caches {
            layer.collect_arrays(&mut arrays);
        }
        let unready: Vec<&MxArray> = arrays
            .into_iter()
            .filter(|arr| !arr.is_available())
            .collect();
        if !unready.is_empty() {
            MxArray::eval_arrays_with_context(
                &unready,
                "clairic_persistent_cache::detach_snapshot_views::eval",
            )?;
        }
    }

    let mut pending: Vec<(DetachTarget, MxArray)> = Vec::new();
    for (layer_idx, layer) in snapshot.caches.iter().enumerate() {
        match layer {
            Qwen3_5LayerCache::Linear(ac) => {
                for slot in 0..ac.len() {
                    // Slot 0 (`conv_state`) is always tiny (`[1, 3, conv_dim]`) and
                    // is typically a split view over a huge `conv_input` allocation
                    // on CUDA / non-fused Metal.
                    if let Some(arr) = ac.get(slot)
                        && let Some(copied) = detach_array_if_view(arr, slot == 0)?
                    {
                        pending.push((
                            DetachTarget::Linear {
                                layer: layer_idx,
                                slot,
                            },
                            copied,
                        ));
                    }
                }
            }
            Qwen3_5LayerCache::FullAttention(kv) => {
                if let Some(keys) = kv.keys_ref()
                    && let Some(copied) = detach_array_if_view(keys, false)?
                {
                    pending.push((DetachTarget::FullKeys { layer: layer_idx }, copied));
                }
                if let Some(values) = kv.values_ref()
                    && let Some(copied) = detach_array_if_view(values, false)?
                {
                    pending.push((DetachTarget::FullValues { layer: layer_idx }, copied));
                }
            }
        }
    }

    if pending.is_empty() {
        return Ok(());
    }

    let refs: Vec<&MxArray> = pending.iter().map(|(_, arr)| arr).collect();
    MxArray::eval_arrays_with_context(
        &refs,
        "clairic_persistent_cache::detach_snapshot_views::copy",
    )?;

    for (target, detached) in pending {
        match target {
            DetachTarget::Linear { layer, slot } => {
                if let Qwen3_5LayerCache::Linear(ac) = &mut snapshot.caches[layer] {
                    ac.set(slot, detached)?;
                }
            }
            DetachTarget::FullKeys { layer } => {
                if let Qwen3_5LayerCache::FullAttention(kv) = &mut snapshot.caches[layer] {
                    kv.set_keys(detached);
                }
            }
            DetachTarget::FullValues { layer } => {
                if let Qwen3_5LayerCache::FullAttention(kv) = &mut snapshot.caches[layer] {
                    kv.set_values(detached);
                }
            }
        }
    }

    Ok(())
}

mod cache_vis {
    use super::{BoundedLru, PrefixSnapshot};
    use crate::array::MxArray;

    /// Model-lifetime, content-addressed LRU caches shared across Clairic requests.
    pub struct ClairicPersistentCache {
        #[cfg(not(feature = "test-hooks"))]
        pub(super) media_features: BoundedLru<String, (MxArray, [i32; 3])>,
        #[cfg(feature = "test-hooks")]
        #[doc(hidden)]
        pub media_features: BoundedLru<String, (MxArray, [i32; 3])>,
        #[cfg(not(feature = "test-hooks"))]
        pub(super) prefix_snapshots: BoundedLru<(String, String), PrefixSnapshot>,
        #[cfg(feature = "test-hooks")]
        #[doc(hidden)]
        pub prefix_snapshots: BoundedLru<(String, String), PrefixSnapshot>,
        #[cfg(any(test, feature = "test-hooks"))]
        #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
        pub(super) enabled_override: Option<bool>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use cache_vis::ClairicPersistentCache;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cache_vis::ClairicPersistentCache;

impl Default for ClairicPersistentCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ClairicPersistentCache {
    pub fn new() -> Self {
        Self {
            media_features: BoundedLru::new(MEDIA_MAX_ENTRIES, MEDIA_MAX_BYTES),
            prefix_snapshots: BoundedLru::new(PREFIX_MAX_ENTRIES, PREFIX_MAX_BYTES),
            #[cfg(any(test, feature = "test-hooks"))]
            enabled_override: None,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn with_limits_for_test(
        enabled: bool,
        media_max_entries: usize,
        media_max_bytes: usize,
        prefix_max_entries: usize,
        prefix_max_bytes: usize,
    ) -> Self {
        Self {
            media_features: BoundedLru::new(media_max_entries, media_max_bytes),
            prefix_snapshots: BoundedLru::new(prefix_max_entries, prefix_max_bytes),
            enabled_override: Some(enabled),
        }
    }

    /// Returns whether cross-request Clairic caching is enabled
    /// (`MLX_CLAIRIC_PERSIST_CACHE=0` disables it; enabled by default).
    #[allow(dead_code)]
    pub fn is_enabled() -> bool {
        *PERSIST_CACHE_ENABLED.get_or_init(|| {
            parse_persist_cache_flag(std::env::var("MLX_CLAIRIC_PERSIST_CACHE").ok().as_deref())
        })
    }

    #[allow(dead_code)]
    fn effective_enabled(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(enabled) = self.enabled_override {
            return enabled;
        }
        Self::is_enabled()
    }

    /// Look up cached vision features by `image_digest`, touching LRU recency
    /// and cloning the `MxArray` handle on hit.
    #[allow(dead_code)]
    pub fn get_media(&mut self, image_digest: &str) -> Option<(MxArray, [i32; 3])> {
        if !self.effective_enabled() {
            return None;
        }
        self.media_features
            .get_by(|key| key.as_str() == image_digest)
            .map(|(features, grid)| (features.clone(), *grid))
    }

    /// Insert vision features keyed by `image_digest`, detaching oversized
    /// slice/strided views so cached entries do not pin larger backing buffers
    /// and charging actual retained backing bytes against the LRU budget.
    /// No-op when disabled, when a single entry exceeds the byte budget, or if
    /// materializing a detached copy fails.
    #[allow(dead_code)]
    pub fn insert_media(&mut self, image_digest: String, mut features: MxArray, grid: [i32; 3]) {
        if !self.effective_enabled() {
            return;
        }
        if self.media_features.max_entries == 0 || features.nbytes() > self.media_features.max_bytes
        {
            return;
        }
        if !features.is_available()
            && let Err(err) = MxArray::eval_arrays_with_context(
                &[&features],
                "clairic_persistent_cache::insert_media::eval",
            )
        {
            tracing::warn!(
                target: "mlx_core::clairic",
                error = %err,
                "Failed to evaluate vision features before persistent caching; skipping insert"
            );
            return;
        }
        match detach_array_if_view(&features, false) {
            Ok(Some(detached)) => {
                if let Err(err) = MxArray::eval_arrays_with_context(
                    &[&detached],
                    "clairic_persistent_cache::insert_media::copy",
                ) {
                    tracing::warn!(
                        target: "mlx_core::clairic",
                        error = %err,
                        "Failed to materialize detached vision features view; skipping insert"
                    );
                    return;
                }
                features = detached;
            }
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::clairic",
                    error = %err,
                    "Failed to detach oversized vision features view; skipping insert"
                );
                return;
            }
        }
        let bytes = retained_array_bytes(&features);
        let _ = self
            .media_features
            .insert(image_digest, (features, grid), bytes);
    }

    /// Look up a cached `B=1` prefix snapshot keyed strictly by
    /// `(media_content_digest, prefix_hash)`, touching LRU recency on hit.
    #[allow(dead_code)]
    pub fn get_prefix(
        &mut self,
        media_content_digest: &str,
        prefix_hash: &str,
    ) -> Option<&PrefixSnapshot> {
        if !self.effective_enabled() {
            return None;
        }
        self.prefix_snapshots.get_by(|(media_digest, tok_hash)| {
            media_digest.as_str() == media_content_digest && tok_hash.as_str() == prefix_hash
        })
    }

    /// Insert a `B=1` prefix snapshot keyed strictly by
    /// `(media_content_digest, prefix_hash)`, detaching view-backed layer state
    /// (such as GDN `conv_state` split views) so parent allocations are
    /// released immediately and charging actual retained backing bytes
    /// (`arr.nbytes().max(arr.backing_buffer_bytes())`) against the LRU budget.
    /// Evicts oldest entries when over count or byte budget.
    ///
    /// Returns `None` when stored in the persistent cache, or `Some(snapshot)`
    /// when declined (persistent cache disabled, single entry exceeds the byte
    /// budget, or view detachment fails), allowing the caller to retain it in
    /// request-local storage.
    #[allow(dead_code)]
    pub fn insert_prefix(
        &mut self,
        media_content_digest: String,
        prefix_hash: String,
        mut snapshot: PrefixSnapshot,
    ) -> Option<PrefixSnapshot> {
        if !self.effective_enabled() {
            return Some(snapshot);
        }
        // Reject entries whose logical size already exceeds the budget before
        // paying any copy/eval work to detach views.
        if self.prefix_snapshots.max_entries == 0
            || estimate_prefix_bytes(&snapshot) > self.prefix_snapshots.max_bytes
        {
            return Some(snapshot);
        }
        if let Err(err) = detach_snapshot_views(&mut snapshot) {
            tracing::warn!(
                target: "mlx_core::clairic",
                error = %err,
                "Failed to detach views from prefix snapshot; skipping persistent cache insert"
            );
            return Some(snapshot);
        }
        let bytes = estimate_retained_prefix_bytes(&snapshot);
        self.prefix_snapshots
            .insert((media_content_digest, prefix_hash), snapshot, bytes)
    }

    /// Evict the oldest cached prefix snapshot to relieve memory pressure.
    /// Returns `true` if an entry was evicted, `false` if empty.
    #[allow(dead_code)]
    pub fn evict_oldest_prefix(&mut self) -> bool {
        self.prefix_snapshots.evict_oldest()
    }

    /// Evict the oldest cached vision feature entry to relieve memory pressure.
    /// Returns `true` if an entry was evicted, `false` if empty.
    #[allow(dead_code)]
    pub fn evict_oldest_media(&mut self) -> bool {
        self.media_features.evict_oldest()
    }

    /// Drop all cached vision features and prefix snapshots.
    pub fn clear(&mut self) {
        self.media_features.clear();
        self.prefix_snapshots.clear();
    }
}
