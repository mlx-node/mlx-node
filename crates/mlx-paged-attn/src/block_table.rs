//! Block table for mapping logical blocks to physical blocks
//!
//! Each sequence maintains a list of logical blocks (0, 1, 2, ...)
//! that map to physical blocks in the KV cache.

use crate::block_allocator::PhysicalBlock;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TABLE_IDENTITY: AtomicU64 = AtomicU64::new(1);

fn next_table_identity() -> u64 {
    let mut id = NEXT_TABLE_IDENTITY.load(Ordering::Relaxed);
    loop {
        match NEXT_TABLE_IDENTITY.compare_exchange_weak(
            id,
            id.saturating_add(1),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(previous) => return previous,
            Err(current) => id = current,
        }
    }
}

/// Block table entry for a single sequence
#[derive(Debug)]
pub struct SequenceBlockTable {
    /// Distinguishes a recycled sequence ID from its previous physical table.
    metadata_identity: u64,
    /// Sequence ID
    pub seq_id: u32,

    /// List of physical blocks in order
    /// blocks[i] contains KV cache for tokens [i*block_size, (i+1)*block_size)
    blocks: Vec<Arc<PhysicalBlock>>,

    /// Number of tokens currently in the sequence
    num_tokens: u32,

    /// Block size (tokens per block)
    block_size: u32,

    /// Monotonic identity of the physical block-id sequence. Token-cursor
    /// changes deliberately do not affect this revision: consumers use it to
    /// retain materialized block-table metadata while only `num_tokens`
    /// advances. Any API that can add, replace, remove, or reorder physical
    /// blocks must bump it before returning.
    physical_revision: u64,
}

impl SequenceBlockTable {
    /// Create a new block table for a sequence
    pub fn new(seq_id: u32, block_size: u32) -> Self {
        Self {
            metadata_identity: next_table_identity(),
            seq_id,
            blocks: Vec::new(),
            num_tokens: 0,
            block_size,
            physical_revision: 0,
        }
    }

    fn bump_physical_revision(&mut self) {
        self.physical_revision = self.physical_revision.saturating_add(1);
    }

    /// Add a block to the sequence
    pub fn add_block(&mut self, block: Arc<PhysicalBlock>) {
        self.blocks.push(block);
        self.bump_physical_revision();
    }

    /// Append a batch of owned blocks to the sequence, bumping
    /// `physical_revision` once if any block was added.
    ///
    /// When the table is empty, transfers `blocks`'s backing buffer in O(1)
    /// without copying pointers or cloning any `Arc` handles.
    pub fn append_blocks(&mut self, mut blocks: Vec<Arc<PhysicalBlock>>) {
        if blocks.is_empty() {
            return;
        }
        if self.blocks.is_empty() {
            self.blocks = blocks;
        } else {
            self.blocks.append(&mut blocks);
        }
        self.bump_physical_revision();
    }

    /// Clone and append a slice of blocks to the sequence, reserving capacity
    /// once and bumping `physical_revision` once if `blocks` is non-empty.
    pub fn extend_blocks_cloned(&mut self, blocks: &[Arc<PhysicalBlock>]) {
        if blocks.is_empty() {
            return;
        }
        self.blocks.reserve(blocks.len());
        self.blocks.extend(blocks.iter().cloned());
        self.bump_physical_revision();
    }

    /// Remove and return tail blocks past `target_blocks` (for rolling back
    /// uncommitted lookahead reservations). Bumps `physical_revision` iff any
    /// block is removed.
    pub fn truncate_blocks(&mut self, target_blocks: usize) -> Vec<Arc<PhysicalBlock>> {
        if target_blocks >= self.blocks.len() {
            return Vec::new();
        }
        let removed = self.blocks.split_off(target_blocks);
        self.bump_physical_revision();
        removed
    }

    /// Replace a block at the given index (for copy-on-write)
    ///
    /// # Returns
    /// * `true` if the block was successfully replaced
    /// * `false` if the index was out of bounds
    pub fn replace_block(&mut self, index: usize, block: Arc<PhysicalBlock>) -> bool {
        if index < self.blocks.len() {
            self.blocks[index] = block;
            self.bump_physical_revision();
            true
        } else {
            false
        }
    }

    /// Pop the trailing physical block from this sequence, bumping
    /// `physical_revision` if a block was removed.
    pub fn pop_block(&mut self) -> Option<Arc<PhysicalBlock>> {
        let block = self.blocks.pop()?;
        self.bump_physical_revision();
        Some(block)
    }

    /// Get the number of blocks
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Get the number of tokens
    pub fn num_tokens(&self) -> u32 {
        self.num_tokens
    }

    /// Set the number of tokens
    pub fn set_num_tokens(&mut self, num_tokens: u32) {
        self.num_tokens = num_tokens;
    }

    /// Get the blocks
    pub fn blocks(&self) -> &[Arc<PhysicalBlock>] {
        &self.blocks
    }

    /// Revision of the exact physical block-id sequence.
    pub fn physical_revision(&self) -> u64 {
        self.physical_revision
    }

    pub fn metadata_identity(&self) -> u64 {
        self.metadata_identity
    }

    /// Get the block IDs as a vector (for kernel dispatch)
    pub fn block_ids(&self) -> Vec<u32> {
        self.blocks.iter().map(|b| b.block_id).collect()
    }

    /// Calculate the slot index for a given token position
    pub fn slot_index(&self, token_pos: u32) -> (u32, u32) {
        let block_idx = token_pos / self.block_size;
        let offset_in_block = token_pos % self.block_size;
        (block_idx, offset_in_block)
    }

    /// Calculate the absolute slot index for kernel dispatch
    pub fn absolute_slot_index(&self, token_pos: u32) -> Option<i64> {
        let (block_idx, offset_in_block) = self.slot_index(token_pos);
        if (block_idx as usize) < self.blocks.len() {
            let block_id = self.blocks[block_idx as usize].block_id;
            Some(block_id as i64 * self.block_size as i64 + offset_in_block as i64)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_allocator::BlockAllocator;

    #[test]
    fn test_sequence_block_table() {
        let mut allocator = BlockAllocator::new(10, 10, 32);
        let mut table = SequenceBlockTable::new(0, 32);

        // Initially empty
        assert_eq!(table.num_blocks(), 0);
        assert_eq!(table.num_tokens(), 0);

        // Add first block
        let block = allocator.allocate().unwrap();
        table.add_block(block);
        assert_eq!(table.num_blocks(), 1);

        // Add tokens
        table.set_num_tokens(20);
        assert_eq!(table.num_tokens(), 20);
    }

    #[test]
    fn test_slot_index() {
        let table = SequenceBlockTable::new(0, 32);

        assert_eq!(table.slot_index(0), (0, 0));
        assert_eq!(table.slot_index(31), (0, 31));
        assert_eq!(table.slot_index(32), (1, 0));
        assert_eq!(table.slot_index(50), (1, 18));
    }

    #[test]
    fn physical_revision_tracks_only_physical_table_mutations() {
        let mut allocator = BlockAllocator::new(4, 4, 32);
        let mut table = SequenceBlockTable::new(0, 32);
        assert_eq!(table.physical_revision(), 0);

        table.set_num_tokens(1);
        assert_eq!(
            table.physical_revision(),
            0,
            "cursor-only changes must preserve materialized block metadata"
        );

        let first = allocator.allocate().unwrap();
        let replacement = allocator.allocate().unwrap();
        table.add_block(first);
        assert_eq!(table.physical_revision(), 1);
        assert!(table.replace_block(0, replacement));
        assert_eq!(table.physical_revision(), 2);

        assert!(!table.replace_block(1, allocator.allocate().unwrap()));
        assert_eq!(
            table.physical_revision(),
            2,
            "a rejected replacement does not mutate physical identity"
        );

        let extra = allocator.allocate().unwrap();
        let extra_id = extra.block_id;
        table.add_block(extra);
        assert_eq!(table.num_blocks(), 2);
        assert_eq!(table.physical_revision(), 3);

        // No-op truncation does not bump physical_revision.
        assert!(table.truncate_blocks(2).is_empty());
        assert_eq!(table.physical_revision(), 3);

        let removed = table.truncate_blocks(1);
        assert_eq!(removed.len(), 1);
        assert_eq!(removed[0].block_id, extra_id);
        assert_eq!(table.num_blocks(), 1);
        assert_eq!(table.physical_revision(), 4);
    }

    #[test]
    fn append_and_extend_blocks_bump_physical_revision_once_per_nonempty_batch() {
        let mut allocator = BlockAllocator::new(6, 6, 32);
        let mut table = SequenceBlockTable::new(0, 32);
        assert_eq!(table.physical_revision(), 0);

        // Empty batches are no-ops.
        table.append_blocks(Vec::new());
        table.extend_blocks_cloned(&[]);
        assert_eq!(table.physical_revision(), 0);
        assert_eq!(table.num_blocks(), 0);

        // Moving into an empty table transfers ownership and bumps revision once.
        let b0 = allocator.allocate().unwrap();
        let b1 = allocator.allocate().unwrap();
        let ids_first = [b0.block_id, b1.block_id];
        table.append_blocks(vec![b0, b1]);
        assert_eq!(table.physical_revision(), 1);
        assert_eq!(table.block_ids(), ids_first);

        // Appending onto a non-empty table preserves order and bumps revision once.
        let b2 = allocator.allocate().unwrap();
        let b3 = allocator.allocate().unwrap();
        let b2_id = b2.block_id;
        let b3_id = b3.block_id;
        table.append_blocks(vec![b2, b3]);
        assert_eq!(table.physical_revision(), 2);
        assert_eq!(
            table.block_ids(),
            [ids_first[0], ids_first[1], b2_id, b3_id]
        );

        // Cloning from a slice bumps revision once.
        let b4 = allocator.allocate().unwrap();
        let b5 = allocator.allocate().unwrap();
        let slice = [b4, b5];
        table.extend_blocks_cloned(&slice);
        assert_eq!(table.physical_revision(), 3);
        assert_eq!(
            table.block_ids(),
            [
                ids_first[0],
                ids_first[1],
                b2_id,
                b3_id,
                slice[0].block_id,
                slice[1].block_id
            ]
        );
    }
}
