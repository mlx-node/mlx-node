//! Shared helpers for int8 paged KV pool tests (used by both in-crate model
//! tests and out-of-crate `mlx-core-tests` suites).

use std::sync::{Arc, Mutex};

use mlx_paged_attn::metal::MetalDtype;
use mlx_paged_attn::{BlockAllocator, LayerKVPool, PagedAttentionConfig};

use super::paged_kv_cache_adapter::PagedKVCacheAdapter;
use crate::array::{DType, MxArray};

const HEADS: usize = 2;
const DIM: usize = 128;
const BS: usize = 16;
const LAYERS: u32 = 2;

pub fn pool_config() -> PagedAttentionConfig {
    PagedAttentionConfig {
        block_size: BS as u32,
        gpu_memory_mb: 256,
        head_size: DIM as u32,
        num_kv_heads: HEADS as u32,
        num_layers: LAYERS,
        max_seq_len: Some(1024),
        max_batch_size: Some(4),
    }
}

/// An adapter over a Shared int8 pool, `None` without Metal.
pub fn int8_adapter(
    num_blocks: u32,
    max_blocks: u32,
) -> Option<(PagedKVCacheAdapter, Arc<LayerKVPool>)> {
    adapter_for(pool_config(), num_blocks, max_blocks, MetalDtype::Int8)
}

pub fn adapter_for(
    config: PagedAttentionConfig,
    num_blocks: u32,
    max_blocks: u32,
    dtype: MetalDtype,
) -> Option<(PagedKVCacheAdapter, Arc<LayerKVPool>)> {
    adapter_with_layout(
        config,
        num_blocks,
        max_blocks,
        dtype,
        mlx_paged_attn::PageLayout::default(),
    )
}

/// [`adapter_for`] over a pool of `layout`'s pages.
pub fn adapter_with_layout(
    config: PagedAttentionConfig,
    num_blocks: u32,
    max_blocks: u32,
    dtype: MetalDtype,
    layout: mlx_paged_attn::PageLayout,
) -> Option<(PagedKVCacheAdapter, Arc<LayerKVPool>)> {
    let block_size = config.block_size;
    let pool = match LayerKVPool::new_with_layout(config, num_blocks, max_blocks, dtype, layout) {
        Ok(pool) => Arc::new(pool),
        Err(error) => {
            eprintln!("skipping int8 adapter test: {error}");
            return None;
        }
    };
    let allocator = Arc::new(Mutex::new(BlockAllocator::new(
        num_blocks, max_blocks, block_size,
    )));
    let adapter = PagedKVCacheAdapter::new(allocator, pool.clone(), block_size).expect("adapter");
    Some((adapter, pool))
}

/// `[tokens, heads, dim]` bf16 rows and their f32 values. Token 1 head 0 is
/// a zero row; every row has exact `.5` quotients somewhere. With a gain, each
/// row times `gain · 2^((3t + h) mod 5)` (powers of two, exact in bf16), so
/// neighbouring rows carry different scales.
pub fn shaped_rows(
    tokens: usize,
    heads: usize,
    dim: usize,
    seed: u32,
    gain: Option<f32>,
) -> (MxArray, Vec<f32>) {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut values = Vec::with_capacity(tokens * heads * dim);
    for token in 0..tokens {
        for head in 0..heads {
            let row_gain =
                gain.map_or(1.0, |gain| gain * (1u32 << ((3 * token + head) % 5)) as f32);
            for _ in 0..dim {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = ((state >> 8) % 511) as f32 / 2.0 - 127.5;
                values.push(if token == 1 && head == 0 {
                    0.0
                } else {
                    value * row_gain
                });
            }
        }
    }
    let shape = [tokens as i64, heads as i64, dim as i64];
    let array = MxArray::from_float32(&values, &shape)
        .and_then(|array| array.astype(DType::BFloat16))
        .expect("bf16 rows");
    let exact = array
        .astype(DType::Float32)
        .and_then(|array| array.to_float32())
        .expect("rows back to f32")
        .to_vec();
    (array, exact)
}

/// Splash `splash_store_kv_row`: `clamp(rint(v * 127 / max), ±127)`,
/// scale `max / 127`, a zero row gives 0 / 0.
pub fn quantize(row: &[f32]) -> (Vec<i8>, f32) {
    let max = row.iter().fold(0.0f32, |max, value| max.max(value.abs()));
    if max == 0.0 {
        return (vec![0; row.len()], 0.0);
    }
    let q = row
        .iter()
        .map(|value| {
            ((value * 127.0f32) / max)
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8
        })
        .collect();
    (q, max / 127.0f32)
}
