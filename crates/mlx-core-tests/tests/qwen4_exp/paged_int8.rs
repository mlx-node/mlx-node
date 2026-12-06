//! Copies of `mlx_core::transformer::paged_int8_tests` helpers (a `#[cfg(test)]`
//! module of the lib); keep them in step with the originals.

use std::sync::{Arc, Mutex};

use mlx_core::array::{DType, MxArray};
use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
use mlx_paged_attn::metal::MetalDtype;
use mlx_paged_attn::{BlockAllocator, LayerKVPool, PagedAttentionConfig};

/// An adapter over a pool of `layout`'s pages, `None` without Metal.
pub(crate) fn adapter_with_layout(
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
/// a zero row; with a gain, each row times `gain · 2^((3t + h) mod 5)`
/// (powers of two, exact in bf16), so neighbouring rows carry different
/// scales.
pub(crate) fn shaped_rows(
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

/// `[n, H, D]` rows -> `[1, H, n, D]`, the dense readers' layout.
pub(crate) fn heads_major(rows: &MxArray, tokens: usize, heads: usize, dim: usize) -> MxArray {
    rows.reshape(&[1, tokens as i64, heads as i64, dim as i64])
        .and_then(|rows| rows.transpose(Some(&[0, 2, 1, 3])))
        .and_then(|rows| rows.copy())
        .expect("heads-major rows")
}

pub(crate) fn bits(array: &MxArray) -> Vec<u16> {
    assert_eq!(array.dtype().unwrap(), DType::BFloat16);
    array.to_uint16_native().expect("bf16 bits")
}
