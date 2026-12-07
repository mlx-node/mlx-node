//! Shared helpers for part-page restore tests (used by both in-crate
//! `qwen3_5/dflash2_state/disk/part_page_tests.rs` and out-of-crate
//! `mlx-core-tests`).

use mlx_paged_attn::{
    ColdCacheBlock, ColdCacheFingerprint, ColdCacheKey, ColdCacheLayout, ColdLayerBlock,
    LayerKVPool,
};

/// Rows of an int8 page with keys token-major, each byte a function of its
/// row in the whole lineage: K `[KV][rows][D]`, V `[KV][D][rows]`, each
/// side's f32 scales `[KV][rows]` after its plane.
#[derive(Clone, Copy)]
pub struct Rows {
    pub layers: usize,
    pub heads: usize,
    pub dim: usize,
}

impl Rows {
    fn side(self, rows: usize) -> usize {
        self.heads * self.dim * rows + self.heads * rows * 4
    }

    /// The layout of a block of `rows` rows.
    pub fn layout(self, rows: usize) -> ColdCacheLayout {
        ColdCacheLayout {
            block_size: rows as u32,
            num_layers: self.layers as u32,
            num_kv_heads: self.heads as u32,
            head_size: self.dim as u32,
            cache_dtype: "Int8".to_string(),
            key_bytes_per_layer: self.side(rows),
            value_bytes_per_layer: self.side(rows),
        }
    }

    /// One layer of `rows` rows from lineage row `first` on a page of
    /// `page_rows` rows; the rows past `rows` zero. No byte of a written
    /// row is zero.
    pub fn layer(
        self,
        layer: usize,
        first: usize,
        rows: usize,
        page_rows: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let plane = self.heads * self.dim * page_rows;
        let byte = |value: usize, head: usize, row: usize, d: usize| {
            (1 + (row * 7 + d * 3 + head * 5 + layer * 11 + value * 13) % 250) as u8
        };
        let scale = |value: usize, head: usize, row: usize| {
            let seed = (row * 3 + head * 7 + layer * 13 + value * 17) % 200;
            [
                1 + seed as u8,
                2 + (seed % 100) as u8,
                3 + (seed % 50) as u8,
                0x3f,
            ]
        };
        let mut keys = vec![0u8; self.side(page_rows)];
        let mut values = vec![0u8; self.side(page_rows)];
        for head in 0..self.heads {
            for row in 0..rows {
                for d in 0..self.dim {
                    keys[(head * page_rows + row) * self.dim + d] = byte(0, head, first + row, d);
                    values[(head * self.dim + d) * page_rows + row] = byte(1, head, first + row, d);
                }
                let at = plane + (head * page_rows + row) * 4;
                keys[at..at + 4].copy_from_slice(&scale(0, head, first + row));
                values[at..at + 4].copy_from_slice(&scale(1, head, first + row));
            }
        }
        (keys, values)
    }

    /// Every layer of [`Self::layer`].
    pub fn page(self, first: usize, rows: usize, page_rows: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        (0..self.layers)
            .map(|layer| self.layer(layer, first, rows, page_rows))
            .collect()
    }

    /// The block of `tokens` (lineage rows from `first`) under `key`.
    pub fn block(
        self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        tokens: &[u32],
        first: usize,
    ) -> ColdCacheBlock {
        let rows = tokens.len();
        ColdCacheBlock {
            key,
            fingerprint,
            tokens: tokens.to_vec(),
            layers: self
                .page(first, rows, rows)
                .into_iter()
                .map(|(keys, values)| ColdLayerBlock { keys, values })
                .collect(),
            layout: self.layout(rows),
        }
    }
}

/// Writes rows `from..page_rows` of the page that starts at lineage row
/// `first` into `block`, as a turn's forward does; its rows below `from`
/// stay.
pub fn write_turn_rows(pool: &LayerKVPool, rows: Rows, block: u32, first: usize, from: usize) {
    let page_rows = pool.block_size() as usize;
    let mut held = pool.read_block_all_layers(block).expect("the block");
    for (layer, (keys, values)) in held.iter_mut().enumerate() {
        let (full_keys, full_values) = rows.layer(layer, first, page_rows, page_rows);
        let (kept_keys, kept_values) = rows.layer(layer, first, from, page_rows);
        for at in 0..keys.len() {
            if kept_keys[at] == 0 {
                keys[at] = full_keys[at];
            }
            if kept_values[at] == 0 {
                values[at] = full_values[at];
            }
        }
    }
    let layers: Vec<(&[u8], &[u8])> = held
        .iter()
        .map(|(keys, values)| (keys.as_slice(), values.as_slice()))
        .collect();
    pool.write_block_all_layers(block, &layers)
        .expect("the turn's rows");
}
