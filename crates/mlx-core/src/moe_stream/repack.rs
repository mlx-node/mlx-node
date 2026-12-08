//! MXFP4 expert extents repacked on the CPU into bank slots in MLX `mxfp4`
//! form (uint32 E2M1 codes LSB first, uint8 E8M0 scales), one slot = one
//! expert of one projection. Same bytes as the whole-file loader's
//! `decode_affine_band_into` (tested), with a nibble shuffle per block
//! instead of its per-code bit packing (NEON on aarch64).

use napi::{Error, Result};

use crate::array::alloc::{DstPtrs, OutLayout, SendPtr};
use crate::utils::gguf::GgufTensorType;

const MXFP4: GgufTensorType = GgufTensorType::MXFP4;
/// GGUF block: E8M0 scale byte + 16 bytes of codes.
const BLOCK: usize = 17;
/// MLX codes of one block: 32 x 4 bits.
const CODES: usize = 16;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("moe_stream repack: {msg}"))
}

/// Destination of one projection's bank: `slots` experts of
/// `rows_per_slot` rows of `k` values.
#[derive(Clone, Copy, Debug)]
pub struct SlotRepack {
    dst: DstPtrs,
    slots: usize,
    rows_per_slot: usize,
}

impl SlotRepack {
    /// # Safety
    /// `weight` addresses `slots * rows_per_slot * k / 8` u32 and `scales`
    /// `slots * rows_per_slot * k / 32` bytes. Both stay valid, and no one
    /// else touches a slot, while a read into that slot is in flight.
    pub unsafe fn mxfp4(
        weight: *mut u32,
        scales: *mut u8,
        slots: usize,
        rows_per_slot: usize,
        k: usize,
    ) -> Result<Self> {
        Self::from_dst(
            DstPtrs {
                weight: SendPtr(weight.cast()),
                scales: Some(SendPtr(scales)),
                biases: None,
                rows: slots
                    .checked_mul(rows_per_slot)
                    .ok_or_else(|| bad("slots * rows overflows"))?,
                k,
                layout: OutLayout::RowMajor,
            },
            rows_per_slot,
        )
    }

    /// A whole `RepackDst::alloc` destination of a 3-D MXFP4 tensor.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn from_dst(dst: DstPtrs, rows_per_slot: usize) -> Result<Self> {
        Self::from_dst_inner(dst, rows_per_slot)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_dst(dst: DstPtrs, rows_per_slot: usize) -> Result<Self> {
        Self::from_dst_inner(dst, rows_per_slot)
    }

    fn from_dst_inner(dst: DstPtrs, rows_per_slot: usize) -> Result<Self> {
        if dst.weight.0.is_null() || dst.scales.is_none_or(|s| s.0.is_null()) {
            return Err(bad("null destination"));
        }
        if dst.k == 0 || !dst.k.is_multiple_of(MXFP4.block_size()) {
            return Err(bad(format!("K {} is not a positive multiple of 32", dst.k)));
        }
        if rows_per_slot == 0 || dst.rows == 0 || !dst.rows.is_multiple_of(rows_per_slot) {
            return Err(bad(format!(
                "{} rows do not split into slots of {rows_per_slot}",
                dst.rows
            )));
        }
        if dst.layout != OutLayout::RowMajor || dst.biases.is_some() {
            return Err(bad("MXFP4 slots are row-major without biases"));
        }
        (dst.rows / MXFP4.block_size())
            .checked_mul(dst.k)
            .and_then(|b| b.checked_mul(MXFP4.type_size()))
            .ok_or_else(|| bad("bank size overflows"))?;
        Ok(Self {
            slots: dst.rows / rows_per_slot,
            rows_per_slot,
            dst,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// GGUF bytes of one expert (one slot).
    pub fn slot_bytes(&self) -> u64 {
        (self.rows_per_slot * self.dst.k / MXFP4.block_size() * MXFP4.type_size()) as u64
    }

    pub(crate) fn key(&self, slot: usize) -> (usize, usize) {
        (self.dst.weight.0 as usize, slot)
    }

    pub fn rows_per_slot(&self) -> usize {
        self.rows_per_slot
    }

    /// GGUF bytes of one row.
    pub fn row_bytes(&self) -> usize {
        self.dst.k / MXFP4.block_size() * BLOCK
    }

    /// Repack one expert's GGUF blocks into `slot`. The caller owns the slot.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn write(&self, slot: usize, blocks: &[u8]) -> Result<()> {
        self.write_rows(slot, 0, self.rows_per_slot, blocks)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn write(&self, slot: usize, blocks: &[u8]) -> Result<()> {
        self.write_rows(slot, 0, self.rows_per_slot, blocks)
    }

    /// Repack rows `[row0, row0 + rows)` of one expert (`blocks` = exactly
    /// those rows' GGUF blocks) into `slot`. The caller owns those rows.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn write_rows(
        &self,
        slot: usize,
        row0: usize,
        rows: usize,
        blocks: &[u8],
    ) -> Result<()> {
        self.write_rows_inner(slot, row0, rows, blocks)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn write_rows(&self, slot: usize, row0: usize, rows: usize, blocks: &[u8]) -> Result<()> {
        self.write_rows_inner(slot, row0, rows, blocks)
    }

    fn write_rows_inner(&self, slot: usize, row0: usize, rows: usize, blocks: &[u8]) -> Result<()> {
        if slot >= self.slots {
            return Err(bad(format!("slot {slot} of {}", self.slots)));
        }
        if row0
            .checked_add(rows)
            .is_none_or(|end| end > self.rows_per_slot)
        {
            return Err(bad(format!(
                "rows {row0}+{rows} of a {}-row slot",
                self.rows_per_slot
            )));
        }
        let per_row = self.dst.k / MXFP4.block_size();
        let n = rows * per_row;
        if blocks.len() != n * BLOCK {
            return Err(bad(format!(
                "expected {} bytes for {rows} rows, got {}",
                n * BLOCK,
                blocks.len()
            )));
        }
        let first = (slot * self.rows_per_slot + row0) * per_row;
        let scales = self
            .dst
            .scales
            .ok_or_else(|| bad("no scales destination"))?;
        // SAFETY: `from_dst`/`mxfp4` contract: the destination holds
        // `slots * rows_per_slot * per_row` blocks of codes and scales; the
        // rows are inside slot `slot` (checked) and owned by the caller.
        let (codes, scales) = unsafe {
            (
                std::slice::from_raw_parts_mut(self.dst.weight.0.add(first * CODES), n * CODES),
                std::slice::from_raw_parts_mut(scales.0.add(first), n),
            )
        };
        mxfp4_blocks_into(blocks, codes, scales);
        Ok(())
    }
}

/// GGUF MXFP4 blocks (value `j < 16` = low nibble of code byte `j`, value
/// `j + 16` = its high nibble) into MLX codes (value `2m` = low nibble of
/// byte `m`, `2m + 1` = high nibble; the uint32 words LSB first on a
/// little-endian host) and E8M0 scales.
pub(crate) fn mxfp4_blocks_into(blocks: &[u8], codes: &mut [u8], scales: &mut [u8]) {
    let n = scales.len();
    assert!(blocks.len() == n * BLOCK && codes.len() == n * CODES);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; every load reads 16 bytes at
        // `i * 17 + 1 < n * 17` and every store writes 16 bytes at `i * 16`,
        // inside the asserted lengths.
        unsafe {
            let mask = vdupq_n_u8(0x0F);
            for i in 0..n {
                let b = blocks.as_ptr().add(i * BLOCK);
                *scales.get_unchecked_mut(i) = *b;
                let q = vld1q_u8(b.add(1));
                let lo = vandq_u8(q, mask);
                let hi = vshrq_n_u8::<4>(q);
                let even = vuzp1q_u8(lo, hi);
                let odd = vuzp2q_u8(lo, hi);
                vst1q_u8(
                    codes.as_mut_ptr().add(i * CODES),
                    vorrq_u8(even, vshlq_n_u8::<4>(odd)),
                );
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    mxfp4_blocks_scalar(blocks, codes, scales);
}

#[cfg(not(feature = "test-hooks"))]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn mxfp4_blocks_scalar(blocks: &[u8], codes: &mut [u8], scales: &mut [u8]) {
    mxfp4_blocks_scalar_inner(blocks, codes, scales);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn mxfp4_blocks_scalar(blocks: &[u8], codes: &mut [u8], scales: &mut [u8]) {
    mxfp4_blocks_scalar_inner(blocks, codes, scales);
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn mxfp4_blocks_scalar_inner(blocks: &[u8], codes: &mut [u8], scales: &mut [u8]) {
    for ((b, c), s) in blocks
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(codes.as_chunks_mut::<CODES>().0)
        .zip(scales.iter_mut())
    {
        *s = b[0];
        let q = &b[1..];
        for m in 0..8 {
            let (x, y) = (q[2 * m], q[2 * m + 1]);
            c[m] = (x & 0x0F) | (y << 4);
            c[m + 8] = (x >> 4) | (y & 0xF0);
        }
    }
}
