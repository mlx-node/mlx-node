use crate::array::{DType, MxArray};
use crate::transformer::KVCache;
use napi::bindgen_prelude::*;

use super::arrays_cache::ArraysCache;
use super::config::Qwen3_5Config;

/// Mixed cache type for Qwen3.5 layers.
///
/// Linear attention layers use ArraysCache (conv_state + recurrent_state).
/// Full attention layers use standard KVCache.
pub enum Qwen3_5LayerCache {
    Linear(ArraysCache),
    FullAttention(KVCache),
}

impl Qwen3_5LayerCache {
    /// Bytes of every linear layer's arrays in `caches`, by their real dtype.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn linear_state_bytes(caches: &[Self]) -> u64 {
        Self::linear_state_bytes_inner(caches)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn linear_state_bytes(caches: &[Self]) -> u64 {
        Self::linear_state_bytes_inner(caches)
    }

    fn linear_state_bytes_inner(caches: &[Self]) -> u64 {
        caches
            .iter()
            .filter_map(|cache| match cache {
                Self::Linear(arrays) => Some(arrays),
                Self::FullAttention(_) => None,
            })
            .flat_map(|arrays| (0..arrays.len()).filter_map(|idx| arrays.get(idx)))
            .fold(0u64, |sum, array| sum.saturating_add(array.nbytes() as u64))
    }

    /// Create a cache for a linear attention layer.
    pub fn new_linear() -> Self {
        Self::Linear(ArraysCache::new(2)) // 2 slots: conv_state, recurrent_state
    }

    /// Create a cache for a full attention layer (BF16 rows).
    pub fn new_full_attention() -> Self {
        Self::FullAttention(KVCache::new())
    }

    /// The per-layer cache slot for decoder layer `index` of `config`: a
    /// GDN state cache for linear layers, a bf16 full-attention K/V cache
    /// otherwise (a pool load's full-attention K/V lives in the pool).
    pub fn for_layer(config: &Qwen3_5Config, index: usize) -> Self {
        if config.is_linear_layer(index) {
            Self::new_linear()
        } else {
            Self::new_full_attention()
        }
    }

    /// One cache slot per decoder layer of `config` (see [`Self::for_layer`]).
    pub fn fresh_layer_caches(config: &Qwen3_5Config) -> Vec<Self> {
        (0..config.num_layers.max(0) as usize)
            .map(|index| Self::for_layer(config, index))
            .collect()
    }

    /// Get as mutable ArraysCache, or None if this is a full-attention cache.
    pub fn as_arrays_cache_mut(&mut self) -> Option<&mut ArraysCache> {
        match self {
            Self::Linear(c) => Some(c),
            _ => None,
        }
    }

    /// Get as mutable KVCache, or None if this is a linear-attention cache.
    pub fn as_kv_cache_mut(&mut self) -> Option<&mut KVCache> {
        match self {
            Self::FullAttention(c) => Some(c),
            _ => None,
        }
    }

    /// Reset the cache.
    pub fn reset(&mut self) {
        match self {
            Self::Linear(c) => c.reset(),
            Self::FullAttention(c) => c.reset(),
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn offset(&self) -> i32 {
        match self {
            Self::Linear(_) => 0,
            Self::FullAttention(c) => c.get_offset(),
        }
    }

    /// Collect references to all stored arrays in this cache slot.
    ///
    /// Gathers arrays for async_eval to prevent compute graph accumulation
    /// across decode steps.
    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        match self {
            Self::Linear(c) => {
                if let Some(arr) = c.get(0) {
                    out.push(arr);
                }
                if let Some(arr) = c.get(1) {
                    out.push(arr);
                }
            }
            Self::FullAttention(c) => {
                if let Some(pk) = c.prefix_keys_ref() {
                    out.push(pk);
                }
                if let Some(pv) = c.prefix_values_ref() {
                    out.push(pv);
                }
                if let Some(k) = c.keys_ref() {
                    out.push(k);
                }
                if let Some(v) = c.values_ref() {
                    out.push(v);
                }
            }
        }
    }

    /// Capture a restore point for speculative decoding.
    ///
    /// * **FullAttention**: a placeholder; its K/V lives in the pool.
    /// * **Linear / GDN**: retains immutable aliases of `conv_state` and
    ///   `recurrent_state`. Each decode step replaces those cache slots with
    ///   new arrays, so the saved handles keep the pre-verify values alive
    ///   without adding copy operations to the graph.
    ///
    /// # Immutable-state invariant
    ///
    /// **Safety contract**: no in-place mutation of `conv_state` /
    /// `recurrent_state` is performed by any forward path in the qwen3_5 /
    /// qwen3_5_moe stack — every decode step replaces the cache slot with a
    /// fresh `MxArray` handle. As long as that contract holds, the alias
    /// is functionally equivalent to a materialized snapshot for the
    /// purposes of speculative decode rollback.
    ///
    /// If a future change introduces in-place mutation on Linear caches
    /// (e.g. writing into an existing `conv_state` buffer rather than
    /// allocating a new one), this API MUST first create independent copies
    /// and evaluate them before the mutation. Evaluating an alias alone does
    /// not detach its storage or protect the snapshot against mutation.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn snapshot(&self) -> Result<Qwen3_5LayerSnapshot> {
        self.snapshot_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn snapshot(&self) -> Result<Qwen3_5LayerSnapshot> {
        self.snapshot_inner()
    }

    fn snapshot_inner(&self) -> Result<Qwen3_5LayerSnapshot> {
        match self {
            Self::FullAttention(_) => Ok(Qwen3_5LayerSnapshot::FullAttention),
            Self::Linear(c) => {
                // Lazy aliases suffice: every GDN state update is functional
                // (`ArraysCache::set` swaps in a new MxArray; `get` yields only
                // &MxArray, so no caller can `overwrite` the stored handle in
                // place). The snapshotted Arc keeps the pre-verify descriptor
                // and buffer alive and untouched until `restore` rebinds it —
                // same values as `.copy()` without ~72 copy kernels per
                // verify cycle.
                let conv_state = c.get(0).cloned();
                let recurrent_state = c.get(1).cloned();
                Ok(Qwen3_5LayerSnapshot::Linear {
                    conv_state,
                    recurrent_state,
                })
            }
        }
    }

    /// Roll the cache back to a previously captured [`Qwen3_5LayerSnapshot`].
    ///
    /// * **FullAttention**: nothing (its K/V lives in the pool).
    /// * **Linear**: swaps `conv_state` / `recurrent_state` back to the
    ///   snapshotted copies.
    ///
    /// Returns an error if the snapshot variant does not match the cache
    /// variant — speculative decoding code must keep the two in lock-step.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn restore(&mut self, snap: &Qwen3_5LayerSnapshot) -> Result<()> {
        match (self, snap) {
            (Self::FullAttention(_), Qwen3_5LayerSnapshot::FullAttention) => Ok(()),
            (
                Self::Linear(c),
                Qwen3_5LayerSnapshot::Linear {
                    conv_state,
                    recurrent_state,
                },
            ) => {
                c.reset();
                if let Some(arr) = conv_state {
                    c.set(0, arr.clone())?;
                }
                if let Some(arr) = recurrent_state {
                    c.set(1, arr.clone())?;
                }
                Ok(())
            }
            (Self::FullAttention(_), Qwen3_5LayerSnapshot::Linear { .. }) => {
                Err(Error::from_reason(
                    "Qwen3_5LayerCache::restore: snapshot is Linear but cache slot is FullAttention",
                ))
            }
            (Self::Linear(_), Qwen3_5LayerSnapshot::FullAttention) => Err(Error::from_reason(
                "Qwen3_5LayerCache::restore: snapshot is FullAttention but cache slot is Linear",
            )),
        }
    }
}

/// Per-layer restore point captured by [`Qwen3_5LayerCache::snapshot`].
///
/// Used by speculative decode: snapshot before drafting,
/// restore (`rollback_after_verify` equivalent) if the verifier rejects.
pub enum Qwen3_5LayerSnapshot {
    /// A full-attention layer: its K/V lives in the pool, which the adapter
    /// rewinds, so there is nothing to keep here.
    FullAttention,
    /// Deep-cloned conv + recurrent state for a GatedDeltaNet layer.
    Linear {
        conv_state: Option<MxArray>,
        recurrent_state: Option<MxArray>,
    },
}

/// Restore `snap` into `caches` and replay the first `steps` recorded tape
/// steps — the eager-MTP GDN rewind both the dense and the MoE stepper drive
/// from their `rollback` and paged `rollback_unemitted` hooks.
///
/// Pure over `(snap, tape, steps)`: `steps == 0` degenerates to a bare
/// snapshot restore. A full-attention layer (no tape) keeps its K/V in the
/// pool, which the adapter rewinds, so its vestigial shell here is skipped.
/// `context` prefixes every error so the caller's family and hook stay
/// identifiable.
pub fn replay_mtp_snapshot_to(
    caches: &mut [Qwen3_5LayerCache],
    snap: &[Qwen3_5LayerSnapshot],
    tape: &[Option<super::gated_delta_net::GdnLayerTape>],
    steps: usize,
    context: &str,
) -> Result<()> {
    if caches.len() != snap.len() || caches.len() != tape.len() {
        return Err(Error::from_reason(format!(
            "{context}: length mismatch (caches {}, snapshot {}, tape {})",
            caches.len(),
            snap.len(),
            tape.len(),
        )));
    }
    for (idx, cache) in caches.iter_mut().enumerate() {
        let Some(layer_tape) = tape[idx].as_ref() else {
            match (&*cache, &snap[idx]) {
                (Qwen3_5LayerCache::FullAttention(_), Qwen3_5LayerSnapshot::FullAttention) => {
                    continue;
                }
                (_, Qwen3_5LayerSnapshot::FullAttention) => {
                    return Err(Error::from_reason(format!(
                        "{context}: layer {idx} has a FullAttention snapshot but its cache \
                         slot is not FullAttention",
                    )));
                }
                (_, Qwen3_5LayerSnapshot::Linear { .. }) => {
                    return Err(Error::from_reason(format!(
                        "{context}: layer {idx} has no GDN tape but a Linear snapshot",
                    )));
                }
            }
        };
        let arrays = cache.as_arrays_cache_mut().ok_or_else(|| {
            Error::from_reason(format!(
                "{context}: layer {idx} has a GDN tape but its cache slot is not Linear",
            ))
        })?;
        let (snap_conv, snap_rec) = match &snap[idx] {
            Qwen3_5LayerSnapshot::Linear {
                conv_state,
                recurrent_state,
            } => (conv_state.as_ref(), recurrent_state.as_ref()),
            Qwen3_5LayerSnapshot::FullAttention => {
                return Err(Error::from_reason(format!(
                    "{context}: layer {idx} GDN tape but FullAttention snapshot",
                )));
            }
        };
        let window = layer_tape.kernel.window_len()? as usize;
        if steps > window {
            return Err(Error::from_reason(format!(
                "{context}: target steps {steps} exceeds recorded window {window} at \
                 layer {idx}",
            )));
        }
        layer_tape.replay_into(arrays, snap_conv, snap_rec, steps)?;
    }
    Ok(())
}

/// Snapshot every layer for the eager-MTP rollback: the GDN state of each
/// Linear slot, and a placeholder for each FullAttention slot (its K/V
/// lives in the pool, rewound through `adapter.rollback_last_tokens`).
pub fn snapshot_all_mtp(caches: &[Qwen3_5LayerCache]) -> Result<Vec<Qwen3_5LayerSnapshot>> {
    caches.iter().map(|c| c.snapshot()).collect()
}

mod flat_dflash2_vis {
    use super::*;

    /// Restore point for the off-Metal DFlash2 lane, whose full-attention K/V
    /// lives in these flat caches rather than in a paged pool.
    pub struct Qwen35FlatSnapshot {
        pub(super) layers: Vec<Qwen35FlatLayerSnapshot>,
    }

    #[derive(Clone)]
    pub struct CudaPendingGdn {
        pub kernel: super::super::gated_delta::GdnKernelTape,
        pub keep: usize,
        /// `None` when the accepted nodes are the contiguous prefix `0..keep`.
        /// `Some(int32[keep])` when a non-contiguous tree branch was accepted.
        pub prev_indices: Option<MxArray>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use flat_dflash2_vis::{CudaPendingGdn, Qwen35FlatSnapshot};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use flat_dflash2_vis::{CudaPendingGdn, Qwen35FlatSnapshot};

enum Qwen35FlatLayerSnapshot {
    FullAttention {
        offset: i32,
    },
    Linear {
        conv_state: Option<MxArray>,
        recurrent_state: Option<MxArray>,
    },
}

#[cfg(not(feature = "test-hooks"))]
pub fn snapshot_flat_dflash2(caches: &[Qwen3_5LayerCache]) -> Result<Qwen35FlatSnapshot> {
    snapshot_flat_dflash2_impl(caches)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn snapshot_flat_dflash2(caches: &[Qwen3_5LayerCache]) -> Result<Qwen35FlatSnapshot> {
    snapshot_flat_dflash2_impl(caches)
}

fn snapshot_flat_dflash2_impl(caches: &[Qwen3_5LayerCache]) -> Result<Qwen35FlatSnapshot> {
    let layers = caches
        .iter()
        .map(|cache| match cache {
            Qwen3_5LayerCache::FullAttention(kv) => Ok(Qwen35FlatLayerSnapshot::FullAttention {
                offset: kv.get_offset(),
            }),
            Qwen3_5LayerCache::Linear(arrays) => Ok(Qwen35FlatLayerSnapshot::Linear {
                conv_state: arrays.get(0).cloned(),
                recurrent_state: arrays.get(1).cloned(),
            }),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Qwen35FlatSnapshot { layers })
}

/// Keep `steps` rows of a flat verify: trim full-attention K/V to the
/// accepted frontier and replay each GDN layer from its pre-verify state.
pub fn replay_flat_dflash2_snapshot_to(
    caches: &mut [Qwen3_5LayerCache],
    snapshot: &Qwen35FlatSnapshot,
    tape: &[Option<super::gated_delta_net::GdnLayerTape>],
    steps: usize,
    context: &str,
) -> Result<()> {
    if caches.len() != snapshot.layers.len() || caches.len() != tape.len() {
        return Err(Error::from_reason(format!(
            "{context}: length mismatch (caches {}, snapshot {}, tape {})",
            caches.len(),
            snapshot.layers.len(),
            tape.len(),
        )));
    }
    let accepted = i32::try_from(steps)
        .map_err(|_| Error::from_reason(format!("{context}: accepted row count exceeds i32")))?;
    for (index, (cache, snapshot)) in caches.iter_mut().zip(&snapshot.layers).enumerate() {
        match (cache, snapshot) {
            (
                Qwen3_5LayerCache::FullAttention(kv),
                Qwen35FlatLayerSnapshot::FullAttention { offset },
            ) => {
                if tape[index].is_some() {
                    return Err(Error::from_reason(format!(
                        "{context}: full-attention layer {index} unexpectedly has a GDN tape"
                    )));
                }
                let target = offset.checked_add(accepted).ok_or_else(|| {
                    Error::from_reason(format!(
                        "{context}: K/V frontier overflows at layer {index}"
                    ))
                })?;
                if target > kv.get_offset() {
                    return Err(Error::from_reason(format!(
                        "{context}: K/V frontier {target} exceeds the verified offset {} at layer {index}",
                        kv.get_offset()
                    )));
                }
                kv.trim(target);
            }
            (
                Qwen3_5LayerCache::Linear(arrays),
                Qwen35FlatLayerSnapshot::Linear {
                    conv_state,
                    recurrent_state,
                },
            ) => {
                let layer_tape = tape[index].as_ref().ok_or_else(|| {
                    Error::from_reason(format!("{context}: GDN layer {index} has no tape"))
                })?;
                let window_len = layer_tape.kernel.window_len()? as usize;
                if steps > window_len {
                    return Err(Error::from_reason(format!(
                        "{context}: accepted rows {steps} exceed the GDN window at layer {index}"
                    )));
                }
                // On full accept (steps == window_len), the verify forward
                // already advanced both conv_state and recurrent_state to the
                // exact post-window frontier; skip the redundant 48-layer replay.
                if steps < window_len {
                    layer_tape.replay_into(
                        arrays,
                        conv_state.as_ref(),
                        recurrent_state.as_ref(),
                        steps,
                    )?;
                }
            }
            (cache, _) => {
                return Err(Error::from_reason(format!(
                    "{context}: layer {index} snapshot kind {} does not match its cache",
                    match cache {
                        Qwen3_5LayerCache::Linear(_) => "FullAttention",
                        Qwen3_5LayerCache::FullAttention(_) => "Linear",
                    }
                )));
            }
        }
    }
    Ok(())
}

/// Pending CUDA GDN recurrent-state fold carried from commit of cycle `c - 1`
/// into verify of cycle `c`. Storing `GdnKernelTape` preserves `(k, v, g, beta)`
/// and `tiled_heads` so [`settle_flat_dflash2_deferred`] can fold it via
/// [`super::gated_delta::GdnKernelTape::replay_recurrent_state`] on `finish()` / `Drop`.
/// Commit a flat DFlash2 verify cycle in CUDA deferred-GDN mode:
/// - FullAttention layers: trim K/V cache to `offset + steps`.
/// - Linear layers: update `cache[0]` (`conv_state`) to the accepted prefix;
///   leave `cache[1]` untouched (it ALREADY holds `S_folded` written by the
///   deferred verify kernel); and record the current cycle's tape + `steps`
///   into `pending_out[index]` so the next verify cycle (or
///   [`settle_flat_dflash2_deferred`]) folds it.
pub fn commit_flat_dflash2_deferred(
    caches: &mut [Qwen3_5LayerCache],
    snapshot: &Qwen35FlatSnapshot,
    tape: &[Option<super::gated_delta_net::GdnLayerTape>],
    steps: usize,
    pending_out: &mut [Option<CudaPendingGdn>],
    context: &str,
) -> Result<()> {
    if caches.len() != snapshot.layers.len()
        || caches.len() != tape.len()
        || caches.len() != pending_out.len()
    {
        return Err(Error::from_reason(format!(
            "{context}: length mismatch (caches {}, snapshot {}, tape {}, pending {})",
            caches.len(),
            snapshot.layers.len(),
            tape.len(),
            pending_out.len(),
        )));
    }
    let accepted = i32::try_from(steps)
        .map_err(|_| Error::from_reason(format!("{context}: accepted row count exceeds i32")))?;
    for (index, (cache, snapshot)) in caches.iter_mut().zip(&snapshot.layers).enumerate() {
        match (cache, snapshot) {
            (
                Qwen3_5LayerCache::FullAttention(kv),
                Qwen35FlatLayerSnapshot::FullAttention { offset },
            ) => {
                if tape[index].is_some() {
                    return Err(Error::from_reason(format!(
                        "{context}: full-attention layer {index} unexpectedly has a GDN tape"
                    )));
                }
                let target = offset.checked_add(accepted).ok_or_else(|| {
                    Error::from_reason(format!(
                        "{context}: K/V frontier overflows at layer {index}"
                    ))
                })?;
                if target > kv.get_offset() {
                    return Err(Error::from_reason(format!(
                        "{context}: K/V frontier {target} exceeds the verified offset {} at layer {index}",
                        kv.get_offset()
                    )));
                }
                kv.trim(target);
                pending_out[index] = None;
            }
            (
                Qwen3_5LayerCache::Linear(arrays),
                Qwen35FlatLayerSnapshot::Linear { conv_state, .. },
            ) => {
                let layer_tape = tape[index].as_ref().ok_or_else(|| {
                    Error::from_reason(format!("{context}: GDN layer {index} has no tape"))
                })?;
                let window_len = layer_tape.kernel.window_len()? as usize;
                if steps > window_len {
                    return Err(Error::from_reason(format!(
                        "{context}: accepted rows {steps} exceed the GDN window at layer {index}"
                    )));
                }
                // On full accept (steps == window_len), `cache[0]` already holds
                // the post-window conv state written by verify; on partial accept,
                // slice the accepted prefix from the recorded qkv tape.
                if steps < window_len {
                    layer_tape.replay_conv_into(arrays, conv_state.as_ref(), steps)?;
                }
                // `cache[1]` already holds `S_folded` written by the deferred
                // verify kernel; defer folding this cycle's `steps` rows to the
                // next verify (or settle on finish/drop).
                pending_out[index] = if steps > 0 {
                    Some(CudaPendingGdn {
                        kernel: layer_tape.kernel.clone(),
                        keep: steps,
                        prev_indices: None,
                    })
                } else {
                    None
                };
            }
            (cache, _) => {
                return Err(Error::from_reason(format!(
                    "{context}: layer {index} snapshot kind {} does not match its cache",
                    match cache {
                        Qwen3_5LayerCache::Linear(_) => "FullAttention",
                        Qwen3_5LayerCache::FullAttention(_) => "Linear",
                    }
                )));
            }
        }
    }
    Ok(())
}

/// Commit a speculative tree-verify cycle in CUDA deferred-GDN mode:
/// - Uploads ONE shared `accepted_i32` (`int32[K]`) when `!is_contiguous_prefix`,
///   reused across all 16 FullAttention layers and all 48 GDN layers.
/// - FullAttention layers: fast `trim(offset + K)` when `is_contiguous_prefix`,
///   else in-place race-free compaction via [`KVCache::compact_tree_rows_with_indices`].
/// - Linear layers: rebuilds `cache[0]` (`conv_state`) along `accepted_nodes`
///   (skipping only when `is_chain && is_contiguous_prefix && keep == window_len`);
///   leaves `cache[1]` at `S_folded` and records `CudaPendingGdn` with
///   `prev_indices: accepted_i32.clone()` for the next verify cycle or settle.
#[allow(dead_code, clippy::too_many_arguments)]
#[cfg(not(feature = "test-hooks"))]
pub fn commit_tree_dflash2_deferred(
    caches: &mut [Qwen3_5LayerCache],
    snapshot: &Qwen35FlatSnapshot,
    tape: &[Option<super::gated_delta_net::GdnLayerTape>],
    accepted_nodes: &[usize],
    is_contiguous_prefix: bool,
    is_chain: bool,
    pending_out: &mut [Option<CudaPendingGdn>],
    context: &str,
) -> Result<()> {
    commit_tree_dflash2_deferred_impl(
        caches,
        snapshot,
        tape,
        accepted_nodes,
        is_contiguous_prefix,
        is_chain,
        pending_out,
        context,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn commit_tree_dflash2_deferred(
    caches: &mut [Qwen3_5LayerCache],
    snapshot: &Qwen35FlatSnapshot,
    tape: &[Option<super::gated_delta_net::GdnLayerTape>],
    accepted_nodes: &[usize],
    is_contiguous_prefix: bool,
    is_chain: bool,
    pending_out: &mut [Option<CudaPendingGdn>],
    context: &str,
) -> Result<()> {
    commit_tree_dflash2_deferred_impl(
        caches,
        snapshot,
        tape,
        accepted_nodes,
        is_contiguous_prefix,
        is_chain,
        pending_out,
        context,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
fn commit_tree_dflash2_deferred_impl(
    caches: &mut [Qwen3_5LayerCache],
    snapshot: &Qwen35FlatSnapshot,
    tape: &[Option<super::gated_delta_net::GdnLayerTape>],
    accepted_nodes: &[usize],
    is_contiguous_prefix: bool,
    is_chain: bool,
    pending_out: &mut [Option<CudaPendingGdn>],
    context: &str,
) -> Result<()> {
    if caches.len() != snapshot.layers.len()
        || caches.len() != tape.len()
        || caches.len() != pending_out.len()
    {
        return Err(Error::from_reason(format!(
            "{context}: length mismatch (caches {}, snapshot {}, tape {}, pending {})",
            caches.len(),
            snapshot.layers.len(),
            tape.len(),
            pending_out.len(),
        )));
    }
    if accepted_nodes.len() > 16 {
        return Err(Error::from_reason(format!(
            "{context}: accepted tree node count {} exceeds 16",
            accepted_nodes.len()
        )));
    }
    for (idx, &node) in accepted_nodes.iter().enumerate() {
        if node >= 16 {
            return Err(Error::from_reason(format!(
                "{context}: accepted tree node {node} outside 0..16"
            )));
        }
        if is_contiguous_prefix && node != idx {
            return Err(Error::from_reason(format!(
                "{context}: is_contiguous_prefix set but accepted_nodes[{idx}] == {node}"
            )));
        }
    }
    let keep = accepted_nodes.len();
    let accepted_i32 = if !is_contiguous_prefix && keep > 0 {
        let nodes: Vec<i32> = accepted_nodes.iter().map(|&n| n as i32).collect();
        Some(MxArray::from_int32(&nodes, &[keep as i64])?)
    } else {
        None
    };

    for (index, (cache, snap)) in caches.iter_mut().zip(&snapshot.layers).enumerate() {
        match (cache, snap) {
            (
                Qwen3_5LayerCache::FullAttention(kv),
                Qwen35FlatLayerSnapshot::FullAttention { offset },
            ) => {
                if tape[index].is_some() {
                    return Err(Error::from_reason(format!(
                        "{context}: full-attention layer {index} unexpectedly has a GDN tape"
                    )));
                }
                kv.compact_tree_rows_with_indices(
                    *offset,
                    accepted_nodes,
                    is_contiguous_prefix,
                    accepted_i32.as_ref(),
                )
                .map_err(|e| Error::from_reason(format!("{context}: layer {index}: {e}")))?;
                pending_out[index] = None;
            }
            (
                Qwen3_5LayerCache::Linear(arrays),
                Qwen35FlatLayerSnapshot::Linear { conv_state, .. },
            ) => {
                let layer_tape = tape[index].as_ref().ok_or_else(|| {
                    Error::from_reason(format!("{context}: GDN layer {index} has no tape"))
                })?;
                let window_len = layer_tape.kernel.window_len()? as usize;
                if keep > window_len || accepted_nodes.iter().any(|&node| node >= window_len) {
                    return Err(Error::from_reason(format!(
                        "{context}: accepted nodes {accepted_nodes:?} exceed GDN window {window_len} at layer {index}"
                    )));
                }
                if !(is_chain && is_contiguous_prefix && keep == window_len) {
                    layer_tape.replay_conv_tree_into(
                        arrays,
                        conv_state.as_ref(),
                        accepted_nodes,
                        is_contiguous_prefix,
                        accepted_i32.as_ref(),
                    )?;
                }
                pending_out[index] = if keep > 0 {
                    Some(CudaPendingGdn {
                        kernel: layer_tape.kernel.clone(),
                        keep,
                        prev_indices: accepted_i32.clone(),
                    })
                } else {
                    None
                };
            }
            (cache, _) => {
                return Err(Error::from_reason(format!(
                    "{context}: layer {index} snapshot kind {} does not match its cache",
                    match cache {
                        Qwen3_5LayerCache::Linear(_) => "FullAttention",
                        Qwen3_5LayerCache::FullAttention(_) => "Linear",
                    }
                )));
            }
        }
    }
    Ok(())
}

/// Fold any remaining pending CUDA deferred GDN updates into `caches[i][1]`
/// (`recurrent_state`) via [`super::gated_delta::GdnKernelTape::replay_recurrent_state`]
/// (or [`super::gated_delta::GdnKernelTape::replay_recurrent_state_indices`]
/// for a non-contiguous tree branch) and clear `pending`. Called on `finish()`
/// and `Drop` so subsequent turns or AR fallback see exact settled recurrent states.
#[cfg(not(feature = "test-hooks"))]
pub fn settle_flat_dflash2_deferred(
    caches: &mut [Qwen3_5LayerCache],
    pending: &mut [Option<CudaPendingGdn>],
) -> Result<()> {
    settle_flat_dflash2_deferred_impl(caches, pending)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn settle_flat_dflash2_deferred(
    caches: &mut [Qwen3_5LayerCache],
    pending: &mut [Option<CudaPendingGdn>],
) -> Result<()> {
    settle_flat_dflash2_deferred_impl(caches, pending)
}

fn settle_flat_dflash2_deferred_impl(
    caches: &mut [Qwen3_5LayerCache],
    pending: &mut [Option<CudaPendingGdn>],
) -> Result<()> {
    if caches.len() != pending.len() {
        return Err(Error::from_reason(format!(
            "settle_flat_dflash2_deferred: length mismatch (caches {}, pending {})",
            caches.len(),
            pending.len(),
        )));
    }
    for (cache, slot) in caches.iter_mut().zip(pending.iter_mut()) {
        let Some(p) = slot.take() else {
            continue;
        };
        if p.keep == 0 {
            continue;
        }
        let Qwen3_5LayerCache::Linear(arrays) = cache else {
            return Err(Error::from_reason(
                "settle_flat_dflash2_deferred: pending GDN fold on non-Linear cache slot",
            ));
        };
        let start_state = match arrays.get(1) {
            Some(s) => s.clone(),
            None => {
                let batch = p.kernel.v.shape_at(0)?;
                let num_v_heads = p.kernel.v.shape_at(2)?;
                let v_dim = p.kernel.v.shape_at(3)?;
                let k_dim = p.kernel.q.shape_at(3)?;
                MxArray::zeros(&[batch, num_v_heads, v_dim, k_dim], Some(DType::Float32))?
            }
        };
        let settled = if let Some(indices) = p.prev_indices.as_ref() {
            p.kernel
                .replay_recurrent_state_indices(&start_state, indices, p.keep)?
        } else {
            p.kernel.replay_recurrent_state(&start_state, p.keep)?
        };
        arrays.set(1, settled)?;
    }
    Ok(())
}

/// Restore every layer's cache from a matching slice of snapshots.
///
/// Returns an error if the slice lengths differ or if any variant pair is
/// mismatched (caller is responsible for keeping snapshots aligned with the
/// cache vector).
///
/// # Atomicity
///
/// All variant pairs are pre-validated **before** any cache is mutated.
/// If any pair mismatches, the function returns `Err` and every cache is
/// left in its original state.
#[cfg(feature = "test-hooks")]
pub fn restore_all(caches: &mut [Qwen3_5LayerCache], snaps: &[Qwen3_5LayerSnapshot]) -> Result<()> {
    if caches.len() != snaps.len() {
        return Err(Error::from_reason(format!(
            "Qwen3_5LayerCache::restore_all: cache length {} != snapshot length {}",
            caches.len(),
            snaps.len()
        )));
    }
    // Pre-validate: ensure every (cache, snap) variant pair matches BEFORE
    // mutating anything. This prevents leaving the cache vector in a
    // partially-rolled-back state if a mismatch is detected mid-loop.
    for (idx, (cache, snap)) in caches.iter().zip(snaps.iter()).enumerate() {
        let matches = matches!(
            (cache, snap),
            (
                Qwen3_5LayerCache::FullAttention(_),
                Qwen3_5LayerSnapshot::FullAttention,
            ) | (
                Qwen3_5LayerCache::Linear(_),
                Qwen3_5LayerSnapshot::Linear { .. },
            )
        );
        if !matches {
            let cache_kind = match cache {
                Qwen3_5LayerCache::FullAttention(_) => "FullAttention",
                Qwen3_5LayerCache::Linear(_) => "Linear",
            };
            let snap_kind = match snap {
                Qwen3_5LayerSnapshot::FullAttention => "FullAttention",
                Qwen3_5LayerSnapshot::Linear { .. } => "Linear",
            };
            return Err(Error::from_reason(format!(
                "Qwen3_5LayerCache::restore_all: variant mismatch at index {idx} \
                 (cache is {cache_kind}, snapshot is {snap_kind}); no caches mutated",
            )));
        }
    }
    for (cache, snap) in caches.iter_mut().zip(snaps.iter()) {
        cache.restore(snap)?;
    }
    Ok(())
}
