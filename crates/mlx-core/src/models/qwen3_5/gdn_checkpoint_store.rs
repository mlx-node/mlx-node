//! Bounded retention for materialized GDN recurrent-state checkpoints. A
//! warm turn reads the DEEPEST checkpoint on its lineage.

use std::collections::VecDeque;

/// One resident GDN checkpoint for the root session plus the four child loops
/// the subagent extension ran concurrently. Checkpoints are large (about
/// 147 MiB for the dense 27B checkpoint with the FP32 recurrent state), so
/// keep this a hard bound rather than making it scale with the paged KV pool
/// or the eight-task submission limit.
///
/// The cliff sits exactly at `distinct owners > limit`, where every owner holds
/// one entry and the store is still over cap, so each publish takes somebody's
/// last checkpoint. A `/new` rotation mints a sixth owner id, but the retired
/// root is the one `last_resort_victim` takes first — pinned by
/// `rotating_root_evicts_old_root_and_preserves_new_root_with_four_children`.
pub const GDN_PREFIX_CHECKPOINT_LIMIT: usize = 5;

/// Per-owner retention.
///
/// A prefill publishes ONE boundary, so the slots retain whole SIBLING
/// lineages: several conversations multiplexed over one model all publish
/// under the same implicit owner id. Whether a later turn of the FIRST
/// conversation still finds its own entry therefore depends on this number, and
/// the two outcomes build the GDN recurrent state by different code:
/// `prepare_dense_gdn_prefix_state`'s `checkpoint` arm installs a snapshot the
/// chunked prefill took, its `replay_materialized` arm re-forwards the whole
/// cached prefix through `run_gdn_only_prefill_materialized`. Different span,
/// different accumulation order, different tokens.
///
/// Measured on real weights (qwen3.5-0.8b-mlx-bf16, greedy,
/// `MLX_PAGED_PREFILL_CHUNK_SIZE=2048` as `mlx launch claude` sets it, three
/// conversations over one model, turn 2 of the first):
///
/// ```text
///   cap 4   state=checkpoint           restored 3584  replayed    0
///   cap 2   state=replay_materialized  restored    0  replayed 3584
///           -> emitted text diverges at character 56 of the same prompt
/// ```
pub const GDN_PREFIX_CHECKPOINTS_PER_OWNER: usize = 2;

/// Everything one `prune_gdn_checkpoints` call enforces.
///
/// ```text
///   explicit_root   ->  limit  per_owner
///   false               2      2
///   true                5      2
/// ```
///
/// `explicit_root` is `gdn_root_cache_owner_is_explicit`: without a named root
/// there is no separate global budget to spend, so the per-owner cap is also
/// the global one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnRetentionCaps {
    /// Total entries the store may hold.
    pub limit: usize,
    /// Entries any one owner may hold.
    pub per_owner: usize,
}

pub fn gdn_retention_caps(explicit_root: bool) -> GdnRetentionCaps {
    let per_owner = GDN_PREFIX_CHECKPOINTS_PER_OWNER;
    let limit = if explicit_root {
        GDN_PREFIX_CHECKPOINT_LIMIT
    } else {
        per_owner
    };
    GdnRetentionCaps { limit, per_owner }
}

/// Keep one slot the publishing owner cannot occupy by itself. Equalize the two
/// and a single owner at its own cap fills the store, so the first checkpoint
/// any second owner publishes is already over the global cap and every later
/// turn trades one entry for one entry.
const _: () = assert!(GDN_PREFIX_CHECKPOINTS_PER_OWNER < GDN_PREFIX_CHECKPOINT_LIMIT);

/// Minimal identity needed to decide whether two materialized GDN sidecars
/// belong to the same exact paged-cache lineage.
///
/// The block-hash chain is load-bearing: token ancestry alone is insufficient
/// when VLM extra keys or a cache salt differ. Each hash already commits to the
/// preceding hash, the block's tokens, and that block's extra keys (including
/// the first-block salt), so a chain prefix is the same identity used by the
/// paged allocator itself.
pub trait GdnCheckpointLineage {
    fn owner_id(&self) -> &str;
    fn prefix_len(&self) -> u32;
    fn block_size(&self) -> u32;
    fn final_block_hash(&self) -> u64;
    fn tokens(&self) -> &[u32];
    fn block_hashes(&self) -> &[u64];
}

/// Replay into a staged GDN cache and publish it only after the replay succeeds.
///
/// Materialized replay is fallible after it has already mutated recurrent
/// state. Keeping that state local prevents a failed prefix preparation from
/// leaving the model's active cache partially advanced.
#[cfg(not(feature = "test-hooks"))]
pub fn replay_gdn_cache_and_commit<T, E, F>(
    active: &mut Option<T>,
    staged: T,
    replay: F,
) -> Result<(), E>
where
    F: FnOnce(&mut T) -> Result<(), E>,
{
    replay_gdn_cache_and_commit_impl(active, staged, replay)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn replay_gdn_cache_and_commit<T, E, F>(
    active: &mut Option<T>,
    staged: T,
    replay: F,
) -> Result<(), E>
where
    F: FnOnce(&mut T) -> Result<(), E>,
{
    replay_gdn_cache_and_commit_impl(active, staged, replay)
}

fn replay_gdn_cache_and_commit_impl<T, E, F>(
    active: &mut Option<T>,
    mut staged: T,
    replay: F,
) -> Result<(), E>
where
    F: FnOnce(&mut T) -> Result<(), E>,
{
    replay(&mut staged)?;
    *active = Some(staged);
    Ok(())
}

pub fn is_strict_ancestor<T: GdnCheckpointLineage>(ancestor: &T, descendant: &T) -> bool {
    ancestor.block_size() == descendant.block_size()
        && ancestor.tokens().len() < descendant.tokens().len()
        && ancestor.block_hashes().len() < descendant.block_hashes().len()
        && descendant.tokens().starts_with(ancestor.tokens())
        && descendant
            .block_hashes()
            .starts_with(ancestor.block_hashes())
}

pub fn is_same_owner_ancestor<T: GdnCheckpointLineage>(ancestor: &T, descendant: &T) -> bool {
    ancestor.owner_id() == descendant.owner_id() && is_strict_ancestor(ancestor, descendant)
}

/// Which owners' checkpoints an eviction search is allowed to take from.
#[derive(Clone, Copy)]
enum OwnerScope<'a> {
    Any,
    Only(&'a str),
}

impl OwnerScope<'_> {
    fn admits(self, owner_id: &str) -> bool {
        match self {
            OwnerScope::Any => true,
            OwnerScope::Only(only) => owner_id == only,
        }
    }
}

/// First entry, in publish order, whose owner would still hold a checkpoint
/// after it is dropped.
fn owner_with_a_spare<T: GdnCheckpointLineage>(
    checkpoints: &VecDeque<T>,
    scope: OwnerScope<'_>,
) -> Option<usize> {
    (0..checkpoints.len()).find(|&idx| {
        let owner = checkpoints[idx].owner_id();
        scope.admits(owner)
            && checkpoints
                .iter()
                .filter(|checkpoint| checkpoint.owner_id() == owner)
                .count()
                > 1
    })
}

/// First same-owner ancestor in publish order. On a monotone lineage that is
/// the SHALLOWEST rung, so repeated pruning keeps the deepest entries.
fn first_same_owner_ancestor<T: GdnCheckpointLineage>(
    checkpoints: &VecDeque<T>,
    scope: OwnerScope<'_>,
) -> Option<usize> {
    (0..checkpoints.len()).find(|&idx| {
        scope.admits(checkpoints[idx].owner_id())
            && checkpoints.iter().enumerate().any(|(other_idx, other)| {
                other_idx != idx && is_same_owner_ancestor(&checkpoints[idx], other)
            })
    })
}

/// Least-recent entry that is the LAST one its owner holds, skipping the root.
///
/// This is the only eviction that takes an owner's warm reuse away rather than
/// just narrowing it: the owner's very next turn re-forwards its whole cached
/// prefix through the GDN layers. Reaching this arm at all means the store
/// holds one entry per owner and is still over cap, i.e. there are more live
/// owners than slots and somebody has to lose.
///
/// Returns `None` when the only entries left are the root's.
fn last_resort_victim<T: GdnCheckpointLineage>(
    checkpoints: &VecDeque<T>,
    scope: OwnerScope<'_>,
    root_owner_id: &str,
) -> Option<usize> {
    (0..checkpoints.len()).find(|&idx| {
        let owner = checkpoints[idx].owner_id();
        scope.admits(owner) && owner != root_owner_id
    })
}

/// Enforce the bounded branch-aware retention policy.
///
/// First the owner cap, dropping that owner's first same-owner ancestor in
/// publish order, else its oldest entry. Then the global cap: the first
/// same-owner ancestor of anyone, then the first entry of an owner holding a
/// spare, then [`last_resort_victim`]. The root's last checkpoint survives
/// any child's publish.
pub fn prune_gdn_checkpoints<T: GdnCheckpointLineage>(
    checkpoints: &mut VecDeque<T>,
    caps: GdnRetentionCaps,
    root_owner_id: &str,
) {
    let owners: Vec<String> = checkpoints
        .iter()
        .map(|checkpoint| checkpoint.owner_id().to_owned())
        .collect();
    for owner in owners {
        while checkpoints
            .iter()
            .filter(|checkpoint| checkpoint.owner_id() == owner)
            .count()
            > caps.per_owner
        {
            let victim =
                first_same_owner_ancestor(checkpoints, OwnerScope::Only(&owner)).or_else(|| {
                    (0..checkpoints.len()).find(|&idx| checkpoints[idx].owner_id() == owner)
                });
            let Some(idx) = victim else {
                break;
            };
            checkpoints.remove(idx);
        }
    }

    while checkpoints.len() > caps.limit {
        let victim = first_same_owner_ancestor(checkpoints, OwnerScope::Any)
            .or_else(|| owner_with_a_spare(checkpoints, OwnerScope::Any))
            .or_else(|| last_resort_victim(checkpoints, OwnerScope::Any, root_owner_id))
            .unwrap_or(0);
        checkpoints.remove(victim);
    }
}

/// Compute every allocator-compatible block hash through `prefix_len`.
pub fn compute_paged_prefix_block_hashes(
    tokens: &[u32],
    prefix_len: u32,
    block_size: u32,
    extra_keys_per_block: &[Vec<u64>],
    cache_salt: u64,
) -> Option<Vec<u64>> {
    if prefix_len == 0 || block_size == 0 || !prefix_len.is_multiple_of(block_size) {
        return None;
    }

    let prefix_len = prefix_len as usize;
    let prefix_tokens = tokens.get(..prefix_len)?;
    let num_blocks = prefix_len / block_size as usize;
    let extra_keys = extra_keys_per_block.get(..num_blocks)?;
    Some(mlx_paged_attn::chain_hashes_per_block(
        prefix_tokens,
        block_size,
        extra_keys,
        cache_salt,
    ))
}

#[cfg(feature = "test-hooks")]
pub fn compute_paged_prefix_block_hash(
    tokens: &[u32],
    prefix_len: u32,
    block_size: u32,
    extra_keys_per_block: &[Vec<u64>],
    cache_salt: u64,
) -> Option<u64> {
    compute_paged_prefix_block_hashes(
        tokens,
        prefix_len,
        block_size,
        extra_keys_per_block,
        cache_salt,
    )
    .and_then(|hashes| hashes.last().copied())
}

/// Find the most recent longest checkpoint on the requested paged-cache
/// lineage.
///
/// PagedAttention may back a cache hit up by one or more complete blocks when
/// the live tail cannot be reused. A sidecar captured at the former live head
/// is then a descendant of the requested prefix and cannot be restored, but an
/// older retained sidecar can still be a valid ancestor. Match that ancestor
/// using the allocator's complete hash chain (which commits to tokens, cache
/// salt, and per-block extra keys), then let the caller replay only the gap.
pub fn find_longest_valid_gdn_checkpoint_index<T, F>(
    checkpoints: &VecDeque<T>,
    owner_id: &str,
    tokens: &[u32],
    requested_prefix_len: u32,
    block_size: u32,
    extra_keys_per_block: &[Vec<u64>],
    cache_salt: u64,
    mut caches_ready: F,
) -> Option<usize>
where
    T: GdnCheckpointLineage,
    F: FnMut(&T) -> bool,
{
    let requested_block_hashes = compute_paged_prefix_block_hashes(
        tokens,
        requested_prefix_len,
        block_size,
        extra_keys_per_block,
        cache_salt,
    )?;

    let mut best: Option<(usize, u32)> = None;
    for (idx, checkpoint) in checkpoints.iter().enumerate() {
        let prefix_len = checkpoint.prefix_len();
        let prefix_len_usize = prefix_len as usize;
        let expected_blocks = prefix_len.checked_div(block_size)? as usize;
        let valid = checkpoint.owner_id() == owner_id
            && prefix_len > 0
            && prefix_len <= requested_prefix_len
            && prefix_len.is_multiple_of(block_size)
            && checkpoint.block_size() == block_size
            && checkpoint.tokens().len() == prefix_len_usize
            && tokens.get(..prefix_len_usize) == Some(checkpoint.tokens())
            && checkpoint.block_hashes().len() == expected_blocks
            && requested_block_hashes.get(..expected_blocks) == Some(checkpoint.block_hashes())
            && checkpoint.block_hashes().last().copied() == Some(checkpoint.final_block_hash())
            && caches_ready(checkpoint);
        if !valid {
            continue;
        }

        // The queue is LRU ordered, so prefer the later entry when duplicate
        // lineage lengths exist.
        if best.is_none_or(|(best_idx, best_len)| {
            prefix_len > best_len || (prefix_len == best_len && idx > best_idx)
        }) {
            best = Some((idx, prefix_len));
        }
    }
    best.map(|(idx, _)| idx)
}
