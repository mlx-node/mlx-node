//! Row-addressable embedding / PLE lookup for `Store`: Metal bank-coalesced
//! batched `WindowBank` LRU, CUDA batched raw-row gather, and background row
//! prefetch.

use super::super::row_fetch::{Fetcher, Job};
use super::{LookupStats, MAX_READ_BYTES, Store, Weight, array_bytes, err};
use crate::array::MxArray;
use napi::Result;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Reader threads for token/PLE rows: 17 random 90 B-2.7 KB reads per token.
/// Direct expert fills yield while these rows are pending.
const ROW_READERS: usize = 32;

/// Maximum inputs per `MxArray::concatenate_many` node in the bank-coalesced
/// gather tree so extreme warm-cache fragmentation never builds a wide concat.
const MAX_CONCAT_FANIN: usize = 32;

/// GGML 16-entry non-linear codebook for `IQ4_NL` (matches `kIQ4NLValues` in
/// `crates/mlx-sys/src/metal/kquant/kquant.h` and `mlx_kquant.cpp`).
#[cfg(unix)]
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Fast IEEE 754 `f32 -> bf16` round-to-nearest-even (RNE) bit manipulation
/// for finite values (`|v| <= 65504 * 128 < 8.4e6`, never overflows BF16).
#[cfg(unix)]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code)
)]
#[inline(always)]
fn f32_to_bf16_rne_finite(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding_bias = 0x7FFFu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Scalar `IQ4_NL` -> BF16 decoder with fast finite-RNE bit manipulation and
/// `half::bf16::from_f32` fallback for Inf/NaN scales (0-ULP bit-exact across
/// all 65,536 `f16` scales × 16 codebook entries).
#[cfg(unix)]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code)
)]
#[inline]
fn decode_iq4nl_row_bf16_scalar(src: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 18);
    for (blk, out) in src
        .as_chunks::<18>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut lut = [0u16; 16];
        if d.is_finite() {
            for (slot, &kv) in lut.iter_mut().zip(&KVALUES_IQ4NL) {
                *slot = f32_to_bf16_rne_finite(d * (kv as f32));
            }
        } else {
            for (slot, &kv) in lut.iter_mut().zip(&KVALUES_IQ4NL) {
                *slot = half::bf16::from_f32(d * (kv as f32)).to_bits();
            }
        }
        let qs = &blk[2..18];
        for lane in 0..16 {
            let b = qs[lane];
            out[lane] = lut[(b & 0x0f) as usize];
            out[lane + 16] = lut[(b >> 4) as usize];
        }
    }
}

#[cfg(all(unix, target_arch = "aarch64", target_endian = "little"))]
const KVALUES_IQ4NL_F32: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

#[cfg(all(unix, target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn round4_bf16_neon(
    vf: std::arch::aarch64::float32x4_t,
    vbias: std::arch::aarch64::uint32x4_t,
    vone: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::uint16x4_t {
    use std::arch::aarch64::*;
    let bits = vreinterpretq_u32_f32(vf);
    let lsb = vandq_u32(vshrq_n_u32::<16>(bits), vone);
    let rounded = vaddq_u32(vaddq_u32(bits, vbias), lsb);
    vshrn_n_u32::<16>(rounded)
}

/// Baseline ARM64 NEON `IQ4_NL` -> BF16 decoder (`vqtbl1q_u8` + `vzip1/2q_u8`,
/// 0-ULP bit-exact with scalar for all 65,536 `f16` scales × 16 codes).
#[cfg(all(unix, target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn decode_iq4nl_row_bf16_neon(src: &[u8], dst: &mut [u16]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 18);
    let vbias = vdupq_n_u32(0x7FFFu32);
    let vone = vdupq_n_u32(1u32);
    let vmask_0f = vdupq_n_u8(0x0fu8);
    // SAFETY: `KVALUES_IQ4NL_F32` has 16 `f32` elements (4 × 4 lanes).
    let (k0, k1, k2, k3) = unsafe {
        let kp = KVALUES_IQ4NL_F32.as_ptr();
        (
            vld1q_f32(kp),
            vld1q_f32(kp.add(4)),
            vld1q_f32(kp.add(8)),
            vld1q_f32(kp.add(12)),
        )
    };
    for (blk, out) in src
        .as_chunks::<18>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let (lut_a, lut_b) = if d.is_finite() {
            let vd = vdupq_n_f32(d);
            // SAFETY: caller enabled `neon` via `#[target_feature(enable = "neon")]`.
            let lo8 = unsafe {
                vcombine_u16(
                    round4_bf16_neon(vmulq_f32(k0, vd), vbias, vone),
                    round4_bf16_neon(vmulq_f32(k1, vd), vbias, vone),
                )
            };
            let hi8 = unsafe {
                vcombine_u16(
                    round4_bf16_neon(vmulq_f32(k2, vd), vbias, vone),
                    round4_bf16_neon(vmulq_f32(k3, vd), vbias, vone),
                )
            };
            (vreinterpretq_u8_u16(lo8), vreinterpretq_u8_u16(hi8))
        } else {
            let mut lut = [0u16; 16];
            for (slot, &kv) in lut.iter_mut().zip(&KVALUES_IQ4NL) {
                *slot = half::bf16::from_f32(d * (kv as f32)).to_bits();
            }
            // SAFETY: `lut` has 16 `u16` elements (2 × 8 lanes).
            unsafe {
                (
                    vreinterpretq_u8_u16(vld1q_u16(lut.as_ptr())),
                    vreinterpretq_u8_u16(vld1q_u16(lut.as_ptr().add(8))),
                )
            }
        };
        let lut_lo = vuzp1q_u8(lut_a, lut_b);
        let lut_hi = vuzp2q_u8(lut_a, lut_b);
        // SAFETY: `blk` is `[u8; 18]` (`blk[2..18]` is 16 bytes) and `out` is
        // `[u16; 32]` (4 × 8 `u16` stores).
        unsafe {
            let qs = vld1q_u8(blk.as_ptr().add(2));
            let idx_lo = vandq_u8(qs, vmask_0f);
            let idx_hi = vshrq_n_u8::<4>(qs);

            let r0_lo = vqtbl1q_u8(lut_lo, idx_lo);
            let r0_hi = vqtbl1q_u8(lut_hi, idx_lo);
            let dst_p = out.as_mut_ptr();
            vst1q_u16(dst_p, vreinterpretq_u16_u8(vzip1q_u8(r0_lo, r0_hi)));
            vst1q_u16(dst_p.add(8), vreinterpretq_u16_u8(vzip2q_u8(r0_lo, r0_hi)));

            let r1_lo = vqtbl1q_u8(lut_lo, idx_hi);
            let r1_hi = vqtbl1q_u8(lut_hi, idx_hi);
            vst1q_u16(dst_p.add(16), vreinterpretq_u16_u8(vzip1q_u8(r1_lo, r1_hi)));
            vst1q_u16(dst_p.add(24), vreinterpretq_u16_u8(vzip2q_u8(r1_lo, r1_hi)));
        }
    }
}

/// Decode one `IQ4_NL` row directly into IEEE BF16 raw `u16` bits.
///
/// Layout per 32-element (18-byte) block (`gguf_kquant.rs` `IQ4NL`):
/// - `blk[0..2]`: little-endian `f16` block scale `d`
/// - `blk[2..18]`: 16 bytes of packed 4-bit codes where byte `lane` stores
///   element `lane` in the low nibble (`& 0x0f`) and element `lane + 16` in
///   the high nibble (`>> 4`).
///
/// Matches `kquant_dequantize` (`bfloat(float(d) * float(kIQ4NLValues[code]))`)
/// bit-for-bit (0 ULP) across all 65,536 `f16` scales.
#[cfg(unix)]
#[inline]
pub(super) fn decode_iq4nl_row_bf16(src: &[u8], dst: &mut [u16]) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory baseline on `aarch64`.
        unsafe { decode_iq4nl_row_bf16_neon(src, dst) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        decode_iq4nl_row_bf16_scalar(src, dst);
    }
}

/// Scalar `Q8_0` -> BF16 decoder with fast finite-RNE bit manipulation and
/// `half::bf16::from_f32` fallback for Inf/NaN scales (0-ULP bit-exact across
/// all 65,536 `f16` scales × 256 `i8` values).
#[cfg(unix)]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code)
)]
#[inline]
fn decode_q8_0_row_bf16_scalar(src: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 34);
    for (blk, out) in src
        .as_chunks::<34>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        if d.is_finite() {
            for (slot, &q) in out.iter_mut().zip(&blk[2..]) {
                *slot = f32_to_bf16_rne_finite(d * (q as i8 as f32));
            }
        } else {
            for (slot, &q) in out.iter_mut().zip(&blk[2..]) {
                *slot = half::bf16::from_f32(d * (q as i8 as f32)).to_bits();
            }
        }
    }
}

/// Baseline ARM64 NEON `Q8_0` -> BF16 decoder (0-ULP bit-exact with scalar for
/// all 65,536 `f16` scales × 256 `i8` values).
#[cfg(all(unix, target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn decode_q8_0_row_bf16_neon(src: &[u8], dst: &mut [u16]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 34);
    let vbias = vdupq_n_u32(0x7FFFu32);
    let vone = vdupq_n_u32(1u32);
    for (blk, out) in src
        .as_chunks::<34>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        if !d.is_finite() {
            for (slot, &q) in out.iter_mut().zip(&blk[2..]) {
                *slot = half::bf16::from_f32(d * (q as i8 as f32)).to_bits();
            }
            continue;
        }
        let vd = vdupq_n_f32(d);
        // SAFETY: `blk` is `[u8; 34]` (`blk[2..34]` is 32 `i8`s = 2 × 16) and
        // `out` is `[u16; 32]` (2 × 2 × 8 `u16` stores); `neon` is enabled.
        unsafe {
            for half_idx in 0..2 {
                let q8 = vld1q_s8(blk.as_ptr().add(2 + half_idx * 16).cast::<i8>());
                let q16_lo = vmovl_s8(vget_low_s8(q8));
                let q16_hi = vmovl_high_s8(q8);

                let f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_lo))), vd);
                let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q16_lo)), vd);
                let f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_hi))), vd);
                let f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q16_hi)), vd);

                let dst_p = out.as_mut_ptr().add(half_idx * 16);
                vst1q_u16(
                    dst_p,
                    vcombine_u16(
                        round4_bf16_neon(f0, vbias, vone),
                        round4_bf16_neon(f1, vbias, vone),
                    ),
                );
                vst1q_u16(
                    dst_p.add(8),
                    vcombine_u16(
                        round4_bf16_neon(f2, vbias, vone),
                        round4_bf16_neon(f3, vbias, vone),
                    ),
                );
            }
        }
    }
}

/// Decode one `Q8_0` row directly into IEEE BF16 raw `u16` bits.
///
/// Layout per 32-element (34-byte) block:
/// - `blk[0..2]`: little-endian `f16` block scale `d`
/// - `blk[2..34]`: 32 signed `i8` codes (`q`)
///
/// Matches GGML `dequantize_row_q8_0` (`bf16(float(d) * float(q))`) bit-for-bit.
#[cfg(unix)]
#[inline]
pub(super) fn decode_q8_0_row_bf16(src: &[u8], dst: &mut [u16]) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory baseline on `aarch64`.
        unsafe { decode_q8_0_row_bf16_neon(src, dst) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        decode_q8_0_row_bf16_scalar(src, dst);
    }
}

/// Handle to an in-flight async PLE row lookup started before Layer 0 and
/// joined at Layer 1 via [`Store::finish_async_ple_lookup`].
#[cfg(unix)]
pub(in super::super) struct AsyncPleLookup {
    handle: super::ple_pool::PleDecodeHandle,
    rows: usize,
    width: usize,
}

#[cfg(not(unix))]
pub(in super::super) struct AsyncPleLookup {
    _never: std::convert::Infallible,
}

/// One lookup window's Metal buffer, shared by the rows it imported. It is
/// released with its last row view, so it is charged whole until then.
pub(super) struct WindowBank {
    pub(super) bytes: u64,
    pub(super) views: usize,
    /// Backing `[retain, width]` decoded Metal buffer for O(1) bank-coalesced `take()`.
    pub(super) buffer: MxArray,
    /// Row ID -> slot index within `buffer` (unique per bank).
    pub(super) slots: HashMap<usize, i32>,
}

/// Concatenate a slice of arrays in bounded fan-in rounds (<= `MAX_CONCAT_FANIN`
/// inputs per MLX concat node).
fn concatenate_bounded(mut parts: Vec<MxArray>) -> Result<MxArray> {
    if parts.len() == 1 {
        return parts
            .pop()
            .ok_or_else(|| err("concatenate_bounded expected non-empty parts"));
    }
    while parts.len() > MAX_CONCAT_FANIN {
        let mut next = Vec::with_capacity(parts.len().div_ceil(MAX_CONCAT_FANIN));
        for chunk in parts.chunks(MAX_CONCAT_FANIN) {
            if chunk.len() == 1 {
                next.push(chunk[0].clone());
            } else {
                next.push(MxArray::concatenate_many(chunk.iter().collect(), Some(0))?);
            }
        }
        parts = next;
    }
    if parts.len() == 1 {
        parts
            .pop()
            .ok_or_else(|| err("concatenate_bounded expected final part"))
    } else {
        MxArray::concatenate_many(parts.iter().collect(), Some(0))
    }
}

/// Read `row_id` directly into `dst` (zero intermediate `Vec<u8>` on Unix and Windows).
fn read_row_into(
    d: &super::Tensor,
    file: &std::fs::File,
    row_id: usize,
    dst: &mut [u8],
) -> Result<()> {
    use crate::utils::gguf_read::ReadAt;
    let (offset, bytes) = d.range(row_id, 1)?;
    if dst.len() != bytes as usize {
        return Err(err("SSD row payload does not match its descriptor"));
    }
    file.read_exact_at(dst, offset).map_err(err)
}

/// One cached raw quantized row in the CUDA host-RAM row cache, with a CLOCK
/// (second-chance) reference bit set on every cache hit.
pub(super) struct RawRowEntry {
    pub(super) bytes: Vec<u8>,
    pub(super) referenced: bool,
}

/// Byte cap for the CUDA host-RAM raw-row cache (`token_embd` /
/// `per_layer_token_embd`). Uses 75% of the row-cache budget up to 768 MiB
/// (3x the original 256 MiB CLOCK cap while keeping host WDDM commit bounded),
/// defaults to 256 MiB when unbounded (`0`), and respects tiny budgets
/// (`< 16 MiB`) verbatim so unit tests can exercise tight eviction bounds.
pub(super) fn cuda_raw_rows_limit(cache_limit: u64) -> u64 {
    if cache_limit == 0 {
        256 << 20
    } else {
        let three_quarters = ((cache_limit as u128 * 3) / 4) as u64;
        three_quarters.min(768 << 20).max(cache_limit.min(16 << 20))
    }
}

/// Borrowed lookup key for `HashMap<(String, usize), RawRowEntry>` so CUDA
/// raw-row cache checks and reads allocate zero `String`s.
trait RawRowKey {
    fn raw_row_key(&self) -> (&str, usize);
}

impl RawRowKey for (String, usize) {
    fn raw_row_key(&self) -> (&str, usize) {
        (self.0.as_str(), self.1)
    }
}

struct RawRowKeyRef<'a>(&'a str, usize);

impl RawRowKey for RawRowKeyRef<'_> {
    fn raw_row_key(&self) -> (&str, usize) {
        (self.0, self.1)
    }
}

impl<'a> std::borrow::Borrow<dyn RawRowKey + 'a> for (String, usize) {
    fn borrow(&self) -> &(dyn RawRowKey + 'a) {
        self
    }
}

impl PartialEq for dyn RawRowKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.raw_row_key() == other.raw_row_key()
    }
}

impl Eq for dyn RawRowKey + '_ {}

impl std::hash::Hash for dyn RawRowKey + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (name, row) = self.raw_row_key();
        name.hash(state);
        row.hash(state);
    }
}

#[inline]
fn raw_row_get_mut<'a>(
    map: &'a mut HashMap<(String, usize), RawRowEntry>,
    name: &str,
    row_id: usize,
) -> Option<&'a mut RawRowEntry> {
    let key = RawRowKeyRef(name, row_id);
    map.get_mut(&key as &(dyn RawRowKey + '_))
}

#[inline]
fn raw_row_contains(
    map: &HashMap<(String, usize), RawRowEntry>,
    name: &str,
    row_id: usize,
) -> bool {
    let key = RawRowKeyRef(name, row_id);
    map.contains_key(&key as &(dyn RawRowKey + '_))
}

/// Borrowed lookup key for `HashMap<(String, usize, usize), Arc<Weight>>` so
/// decoded-row LRU presence checks allocate zero `String`s.
trait CacheKey {
    fn cache_key(&self) -> (&str, usize, usize);
}

impl CacheKey for (String, usize, usize) {
    fn cache_key(&self) -> (&str, usize, usize) {
        (self.0.as_str(), self.1, self.2)
    }
}

struct CacheKeyRef<'a>(&'a str, usize, usize);

impl CacheKey for CacheKeyRef<'_> {
    fn cache_key(&self) -> (&str, usize, usize) {
        (self.0, self.1, self.2)
    }
}

impl<'a> std::borrow::Borrow<dyn CacheKey + 'a> for (String, usize, usize) {
    fn borrow(&self) -> &(dyn CacheKey + 'a) {
        self
    }
}

impl PartialEq for dyn CacheKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.cache_key() == other.cache_key()
    }
}

impl Eq for dyn CacheKey + '_ {}

impl std::hash::Hash for dyn CacheKey + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (name, start, rows) = self.cache_key();
        name.hash(state);
        start.hash(state);
        rows.hash(state);
    }
}

#[inline]
fn cache_contains(
    map: &HashMap<(String, usize, usize), Arc<Weight>>,
    name: &str,
    start: usize,
    rows: usize,
) -> bool {
    let key = CacheKeyRef(name, start, rows);
    map.contains_key(&key as &(dyn CacheKey + '_))
}

impl Store {
    /// True when `name` is an inline-decodable GGUF `IQ4_NL` or `Q8_0` table
    /// (not in `self.banks`) whose rows decode directly into contiguous BF16
    /// via parallel `pread` + NEON without `Fetcher`, `KQuantRepacker` / affine
    /// repack, GPU `mlx_dequantize`, or `WindowBank` LRU churn.
    #[cfg(unix)]
    pub(in super::super) fn can_direct_inline(&self, name: &str) -> bool {
        !self.banks.contains_key(name)
            && self.tensors.get(name).is_some_and(|d| {
                let block_bytes = match d.encoding {
                    super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::IQ4NL) => 18usize,
                    super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::Q8_0) => 34usize,
                    _ => return false,
                };
                let Ok(width) = d.width() else {
                    return false;
                };
                let Ok(row_bytes) = d.row_bytes() else {
                    return false;
                };
                width.is_multiple_of(32)
                    && row_bytes as usize == (width / 32) * block_bytes
                    && self.mapped_files.contains_key(&d.path)
            })
    }

    #[cfg(not(unix))]
    #[inline]
    pub(in super::super) fn can_direct_inline(&self, _name: &str) -> bool {
        false
    }

    #[cfg(unix)]
    fn inline_ple_descriptor(
        &self,
        name: &str,
    ) -> Result<Option<(super::ple_pool::TableIdentity, usize)>> {
        if self.banks.contains_key(name) {
            return Ok(None);
        }
        let Some(d) = self.tensors.get(name) else {
            return Ok(None);
        };
        let format = match d.encoding {
            super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::IQ4NL) => {
                super::ple_pool::InlinePleFormat::Iq4Nl
            }
            super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::Q8_0) => {
                super::ple_pool::InlinePleFormat::Q8_0
            }
            _ => return Ok(None),
        };
        if !self.mapped_files.contains_key(&d.path) {
            return Ok(None);
        }
        let width = d.width()?;
        let total_rows = d.rows()?;
        if !width.is_multiple_of(32) {
            return Ok(None);
        }
        let row_bytes = (width / 32) * format.block_bytes();
        if d.row_bytes()? as usize != row_bytes {
            return Ok(None);
        }
        Ok(Some((
            super::ple_pool::TableIdentity {
                path: d.path.clone(),
                table_offset: d.offset,
                format,
                width,
                row_bytes,
            },
            total_rows,
        )))
    }

    /// True when `name` is an `mmap`-backed safetensors PLE n-gram shard
    /// (FP8/BF16/F16, not in `self.banks`) served by single-buffer host gather.
    #[cfg(unix)]
    fn can_direct_mmap_safe_ple(&self, name: &str) -> bool {
        !self.banks.contains_key(name)
            && name.contains(".ple_embedding.ngram_embedding.")
            && self.tensors.get(name).is_some_and(|d| {
                (matches!(d.encoding, super::Encoding::SafeFp8E4M3(_))
                    || matches!(
                        &d.encoding,
                        super::Encoding::Safe(dt) if matches!(dt.as_str(), "F8_E4M3" | "BF16" | "F16")
                    ))
                    && self.mapped_files.contains_key(&d.path)
            })
    }

    #[cfg(not(unix))]
    #[inline]
    fn can_direct_mmap_safe_ple(&self, _name: &str) -> bool {
        false
    }

    /// True when background `Fetcher` row prefetch is unnecessary for `name`
    /// (already GPU-resident in `self.banks` or served by zero-churn inline
    /// `IQ4_NL` / `Q8_0` -> `BF16` or safetensors PLE decode).
    pub(in super::super) fn skips_row_prefetch(&self, name: &str) -> bool {
        self.banks.contains_key(name)
            || self.can_direct_inline(name)
            || self.can_direct_mmap_safe_ple(name)
    }

    /// Single-buffer host gather across multiple safetensors shards (e.g., 128
    /// FP8/BF16 PLE n-gram shards): reads every requested `(out_row_idx, local_row_id)`
    /// directly via `mmap` (Unix) or `cuda_raw_rows` / `Fetcher` / ascending `pread`,
    /// decodes FP8/BF16/F16 straight into ONE contiguous `u16` buffer in `out_row_idx`
    /// order using each shard's precomputed FP8->BF16 LUT, and returns ONE `MxArray`
    /// of shape `[total_rows, width]`.
    ///
    /// Returns `Ok(None)` if any shard is GPU-resident in `self.banks`, has an
    /// empty path, is not a host-readable FP8/BF16/F16 safetensors tensor, or
    /// mixes incompatible row widths/output dtypes, so callers fall back cleanly.
    pub fn lookup_sharded_rows_host(
        &mut self,
        shards: &[(&str, &[(usize, usize)])],
        total_rows: usize,
    ) -> Result<Option<MxArray>> {
        use crate::utils::gguf_read::ReadAt;

        #[derive(Clone)]
        enum SafeRowDecode {
            Fp8(Arc<[u16; 256]>),
            Bf16,
            F16,
        }

        #[inline]
        fn decode_row(decode: &SafeRowDecode, src: &[u8], dst: &mut [u16]) {
            match decode {
                SafeRowDecode::Fp8(lut) => {
                    for (d, &b) in dst.iter_mut().zip(src.iter()) {
                        *d = lut[b as usize];
                    }
                }
                SafeRowDecode::Bf16 | SafeRowDecode::F16 => {
                    for (d, chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                        *d = u16::from_le_bytes(*chunk);
                    }
                }
            }
        }

        struct ShardSpec<'a> {
            name: &'a str,
            pairs: &'a [(usize, usize)],
            path: std::path::PathBuf,
            offset: u64,
            row_bytes: usize,
            decode: SafeRowDecode,
        }

        if total_rows == 0 || shards.is_empty() {
            return Ok(None);
        }

        let mut width: Option<usize> = None;
        let mut out_is_f16: Option<bool> = None;
        let mut assigned_rows = 0usize;
        let mut specs: Vec<ShardSpec<'_>> = Vec::with_capacity(shards.len());

        for &(name, pairs) in shards {
            if pairs.is_empty() {
                continue;
            }
            if self.banks.contains_key(name) {
                return Ok(None);
            }
            let d = self.descriptor(name)?;
            if d.path.as_os_str().is_empty() {
                return Ok(None);
            }
            let (decode, is_f16, elem_bytes) = match &d.encoding {
                super::Encoding::SafeFp8E4M3(lut) => {
                    (SafeRowDecode::Fp8(Arc::clone(lut)), false, 1usize)
                }
                super::Encoding::Safe(dt) if dt == "F8_E4M3" => (
                    SafeRowDecode::Fp8(Arc::clone(super::default_fp8_bf16_lut())),
                    false,
                    1usize,
                ),
                super::Encoding::Safe(dt) if dt == "BF16" => (SafeRowDecode::Bf16, false, 2usize),
                super::Encoding::Safe(dt) if dt == "F16" => (SafeRowDecode::F16, true, 2usize),
                _ => return Ok(None),
            };
            let w = d.width()?;
            let shard_rows = d.rows()?;
            let row_bytes = d.row_bytes()? as usize;
            if row_bytes == 0 || row_bytes != w.saturating_mul(elem_bytes) {
                return Ok(None);
            }
            if let Some(prev_w) = width {
                if prev_w != w {
                    return Ok(None);
                }
            } else {
                width = Some(w);
            }
            if let Some(prev_f16) = out_is_f16 {
                if prev_f16 != is_f16 {
                    return Ok(None);
                }
            } else {
                out_is_f16 = Some(is_f16);
            }
            for &(out_idx, row_id) in pairs {
                if out_idx >= total_rows || row_id >= shard_rows {
                    return Err(err("Lookup window exceeds tensor or staging bounds"));
                }
            }
            assigned_rows = assigned_rows
                .checked_add(pairs.len())
                .ok_or_else(|| err("Sharded PLE lookup row count overflow"))?;
            specs.push(ShardSpec {
                name,
                pairs,
                path: d.path.clone(),
                offset: d.offset,
                row_bytes,
                decode,
            });
        }

        let (Some(width), Some(out_is_f16)) = (width, out_is_f16) else {
            return Ok(None);
        };
        if assigned_rows != total_rows {
            return Ok(None);
        }
        let total_elems = total_rows
            .checked_mul(width)
            .ok_or_else(|| err("Sharded PLE lookup output size overflow"))?;

        let mut stack_out = [0u16; 2048];
        let mut heap_out = if total_elems <= 2048 {
            Vec::new()
        } else {
            vec![0u16; total_elems]
        };
        let dst: &mut [u16] = if total_elems <= 2048 {
            &mut stack_out[..total_elems]
        } else {
            &mut heap_out
        };

        // `(spec_idx, out_idx, row_id)` for rows not served directly from `mmap` or `cuda_raw_rows`.
        let mut missing: Vec<(usize, usize, usize)> = Vec::new();
        #[cfg(unix)]
        let mut mmap_lookups = 0u64;
        #[cfg(unix)]
        let mut mmap_bytes = 0u64;

        for (spec_idx, spec) in specs.iter().enumerate() {
            #[cfg(unix)]
            if let Some(mapped) = self.mapped_files.get(&spec.path).cloned() {
                for &(out_idx, row_id) in spec.pairs {
                    let byte_off = spec.offset + (row_id as u64) * (spec.row_bytes as u64);
                    if let Some(src) = mapped.slice(byte_off, spec.row_bytes) {
                        let dst_off = out_idx * width;
                        decode_row(&spec.decode, src, &mut dst[dst_off..dst_off + width]);
                        mmap_lookups += 1;
                        mmap_bytes = mmap_bytes.saturating_add(spec.row_bytes as u64);
                    } else {
                        missing.push((spec_idx, out_idx, row_id));
                    }
                }
                continue;
            }
            for &(out_idx, row_id) in spec.pairs {
                LookupStats::count(&self.lookup.lookups);
                if let Some(entry) = raw_row_get_mut(&mut self.cuda_raw_rows, spec.name, row_id)
                    && entry.bytes.len() == spec.row_bytes
                {
                    entry.referenced = true;
                    let dst_off = out_idx * width;
                    decode_row(
                        &spec.decode,
                        &entry.bytes,
                        &mut dst[dst_off..dst_off + width],
                    );
                } else {
                    LookupStats::count(&self.lookup.misses);
                    missing.push((spec_idx, out_idx, row_id));
                }
            }
        }

        #[cfg(unix)]
        if mmap_lookups > 0 {
            self.lookup
                .lookups
                .fetch_add(mmap_lookups, Ordering::Relaxed);
            self.count_bytes_read(mmap_bytes);
        }

        if !missing.is_empty() {
            // Deduplicate `(spec_idx, row_id)` so duplicate rows are read once.
            let mut uniq_map: HashMap<(usize, usize), usize> =
                HashMap::with_capacity(missing.len());
            let mut uniq: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(missing.len());
            for (spec_idx, out_idx, row_id) in missing {
                if let Some(&u_idx) = uniq_map.get(&(spec_idx, row_id)) {
                    uniq[u_idx].2.push(out_idx);
                } else {
                    let u_idx = uniq.len();
                    uniq_map.insert((spec_idx, row_id), u_idx);
                    uniq.push((spec_idx, row_id, vec![out_idx]));
                }
            }

            let raw_limit = self.cuda_raw_rows_budget();
            let mut need_read: Vec<usize> = Vec::new();
            if let Some(fetcher) = self.rows.as_ref() {
                let keys: Vec<(String, usize)> = uniq
                    .iter()
                    .map(|(spec_idx, row_id, _)| (specs[*spec_idx].name.to_owned(), *row_id))
                    .collect();
                let fetched = fetcher.take_many(&keys);
                for (u_idx, item) in fetched.into_iter().enumerate() {
                    let (spec_idx, row_id, ref out_indices) = uniq[u_idx];
                    let spec = &specs[spec_idx];
                    match item {
                        Some((Ok(bytes), late)) if bytes.len() == spec.row_bytes => {
                            LookupStats::count(if late {
                                &self.lookup.late
                            } else {
                                &self.lookup.prefetched
                            });
                            for &out_idx in out_indices {
                                let dst_off = out_idx * width;
                                decode_row(
                                    &spec.decode,
                                    &bytes,
                                    &mut dst[dst_off..dst_off + width],
                                );
                            }
                            self.count_bytes_read(spec.row_bytes as u64);
                            self.insert_cuda_raw_row(spec.name, row_id, bytes, raw_limit);
                        }
                        other => {
                            if other.is_some() {
                                LookupStats::count(&self.lookup.late);
                            }
                            need_read.push(u_idx);
                        }
                    }
                }
            } else {
                need_read.extend(0..uniq.len());
            }

            if !need_read.is_empty() {
                // Sort ascending by `(path, byte_offset)` for sequential disk I/O.
                need_read.sort_unstable_by(|&a, &b| {
                    let (sa, ra, _) = &uniq[a];
                    let (sb, rb, _) = &uniq[b];
                    let spec_a = &specs[*sa];
                    let spec_b = &specs[*sb];
                    let off_a = spec_a.offset + (*ra as u64) * (spec_a.row_bytes as u64);
                    let off_b = spec_b.offset + (*rb as u64) * (spec_b.row_bytes as u64);
                    (&spec_a.path, off_a).cmp(&(&spec_b.path, off_b))
                });
                let mut total_read_bytes = 0u64;
                for u_idx in need_read {
                    let (spec_idx, row_id, ref out_indices) = uniq[u_idx];
                    let spec = &specs[spec_idx];
                    let byte_off = spec.offset + (row_id as u64) * (spec.row_bytes as u64);
                    let file = self.file(&spec.path)?;
                    let mut buf = vec![0u8; spec.row_bytes];
                    file.read_exact_at(&mut buf, byte_off).map_err(err)?;
                    total_read_bytes = total_read_bytes.saturating_add(spec.row_bytes as u64);
                    for &out_idx in out_indices {
                        let dst_off = out_idx * width;
                        decode_row(&spec.decode, &buf, &mut dst[dst_off..dst_off + width]);
                    }
                    self.insert_cuda_raw_row(spec.name, row_id, buf, raw_limit);
                }
                self.count_bytes_read(total_read_bytes);
            }
        }

        let shape = [total_rows as i64, width as i64];
        if out_is_f16 {
            MxArray::from_float16(dst, &shape).map(Some)
        } else {
            MxArray::from_bfloat16(dst, &shape).map(Some)
        }
    }

    /// Submit a non-blocking replaceable background PLE prefetch to [`PlePool`].
    ///
    /// Small batches (`<= 512` unique rows, `<= 128 KiB`) decode into the
    /// bounded `AnchorCache`; larger batches warm the OS page cache via stack
    /// `pread` only with zero cache allocation.
    pub(in super::super) fn prefetch_ple_async(&mut self, name: &str, rows: &[usize]) {
        #[cfg(unix)]
        {
            if rows.is_empty() {
                return;
            }
            let Ok(Some((table, total_rows))) = self.inline_ple_descriptor(name) else {
                return;
            };
            let filtered: Vec<usize>;
            let valid_rows: &[usize] = if rows.iter().all(|&r| r < total_rows) {
                rows
            } else {
                filtered = rows.iter().copied().filter(|&r| r < total_rows).collect();
                if filtered.is_empty() {
                    return;
                }
                &filtered
            };
            let Ok(file) = self.ple_file_for(&table.path) else {
                return;
            };
            let Ok(pool) = self.ple_pool() else {
                return;
            };
            self.ple_prefetch_gen = self.ple_prefetch_gen.wrapping_add(1);
            let generation = self.ple_prefetch_gen;
            pool.submit_prefetch(generation, file, table, valid_rows);
        }
        #[cfg(not(unix))]
        let _ = (name, rows);
    }

    /// Issue non-blocking prefetch hints for `rows` of a table so I/O overlaps
    /// with GPU compute.
    ///
    /// On macOS, `madvise(MADV_WILLNEED)` blocks synchronously on SSD page-ins
    /// so it is NEVER called: eligible inline PLE tables use non-blocking
    /// [`Self::prefetch_ple_async`] into `PlePool` / `AnchorCache`, and other
    /// tables are a no-op. On Linux, `madvise(MADV_WILLNEED)` remains active.
    pub(in super::super) fn advise_mmap_rows(&mut self, name: &str, rows: &[usize]) {
        #[cfg(target_os = "macos")]
        {
            if !rows.is_empty() && self.can_direct_inline(name) {
                self.prefetch_ple_async(name, rows);
            }
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            if rows.is_empty() || self.banks.contains_key(name) {
                return;
            }
            let Some(d) = self.tensors.get(name) else {
                return;
            };
            let Some(mapped) = self.mapped_files.get(&d.path) else {
                return;
            };
            let Ok(total_rows) = d.rows() else {
                return;
            };
            let Ok(row_bytes_u64) = d.row_bytes() else {
                return;
            };
            let Ok(row_bytes) = usize::try_from(row_bytes_u64) else {
                return;
            };
            if row_bytes == 0 {
                return;
            }
            let mut unique: Vec<usize> = rows.iter().copied().filter(|&r| r < total_rows).collect();
            if unique.is_empty() {
                return;
            }
            unique.sort_unstable();
            unique.dedup();
            let mut ranges: Vec<(u64, usize)> = Vec::with_capacity(unique.len());
            for row in unique {
                if let Some(off) = (row as u64)
                    .checked_mul(row_bytes_u64)
                    .and_then(|rel| d.offset.checked_add(rel))
                {
                    ranges.push((off, row_bytes));
                }
            }
            mapped.advise_willneed(&ranges);
        }
        #[cfg(not(unix))]
        let _ = (name, rows);
    }

    /// Start an async parallel `pread` + NEON PLE row lookup on [`PlePool`],
    /// returning `Ok(None)` when `name` is ineligible (or on non-Unix).
    ///
    /// Preserves exact `decodedRowLookups` and `bytes_read` accounting
    /// (`decodedRowMisses`, `self.cache`, `window_banks`, and `rows` untouched).
    pub(in super::super) fn begin_async_ple_lookup(
        &mut self,
        name: &str,
        ids: &[usize],
    ) -> Result<Option<AsyncPleLookup>> {
        #[cfg(unix)]
        {
            if ids.is_empty() {
                return Ok(None);
            }
            let Some((table, total_rows)) = self.inline_ple_descriptor(name)? else {
                return Ok(None);
            };
            if ids.iter().any(|&id| id >= total_rows) {
                return Err(err("Lookup window exceeds tensor or staging bounds"));
            }
            let width = table.width;
            let row_bytes = table.row_bytes;
            let _ = ids
                .len()
                .checked_mul(width)
                .ok_or_else(|| err("Inline PLE lookup output size overflow"))?;
            let file = self.ple_file_for(&table.path)?;
            let pool = self.ple_pool()?;
            let handle = pool.submit_decode(file, table, ids).map_err(err)?;

            self.lookup
                .lookups
                .fetch_add(ids.len() as u64, Ordering::Relaxed);
            self.count_bytes_read((ids.len() as u64).saturating_mul(row_bytes as u64));

            Ok(Some(AsyncPleLookup {
                handle,
                rows: ids.len(),
                width,
            }))
        }
        #[cfg(not(unix))]
        {
            let _ = (name, ids);
            Ok(None)
        }
    }

    /// Join an in-flight [`AsyncPleLookup`] and materialize the contiguous
    /// `[rows, width]` `BFloat16` [`MxArray`].
    pub(in super::super) fn finish_async_ple_lookup(
        &mut self,
        pending: AsyncPleLookup,
    ) -> Result<MxArray> {
        #[cfg(unix)]
        {
            let out = pending.handle.join().map_err(err)?;
            MxArray::from_bfloat16(&out, &[pending.rows as i64, pending.width as i64])
        }
        #[cfg(not(unix))]
        {
            match pending._never {}
        }
    }

    /// Zero-churn inline `IQ4_NL` / `Q8_0` -> `BF16` decode via dedicated
    /// `F_RDAHEAD = 0` `pread` + baseline NEON (`PlePool` for `> 4` rows,
    /// inline stack `pread` + `AnchorCache` check for `<= 4` rows or 0-worker
    /// test mode), avoiding macOS XNU `vm_object` lock contention on `mmap`.
    #[cfg(unix)]
    fn lookup_rows_mmap_inline(
        &mut self,
        name: &str,
        ids: &[usize],
        total_rows: usize,
        width: usize,
    ) -> Result<Option<MxArray>> {
        use std::os::unix::fs::FileExt;
        let Some((table, desc_rows)) = self.inline_ple_descriptor(name)? else {
            return Ok(None);
        };
        if desc_rows != total_rows || table.width != width {
            return Ok(None);
        }
        let total_elems = ids
            .len()
            .checked_mul(width)
            .ok_or_else(|| err("Inline PLE lookup output size overflow"))?;

        #[cfg(not(test))]
        let allow_workers = true;
        #[cfg(test)]
        let allow_workers = self.row_readers;

        if ids.len() > 4 && allow_workers {
            let Some(pending) = self.begin_async_ple_lookup(name, ids)? else {
                return Ok(None);
            };
            return self.finish_async_ple_lookup(pending).map(Some);
        }

        let file = self.ple_file_for(&table.path)?;
        let cache = self
            .ple_pool
            .as_ref()
            .and_then(|pool| pool.anchor_cache_snapshot())
            .filter(|c| c.matches_table(&table));
        let row_bytes = table.row_bytes;
        let shape = [ids.len() as i64, width as i64];

        self.lookup
            .lookups
            .fetch_add(ids.len() as u64, Ordering::Relaxed);
        self.count_bytes_read((ids.len() as u64).saturating_mul(row_bytes as u64));

        let decode_inline_pread = |dst: &mut [u16]| -> Result<()> {
            let mut stack_raw = [0u8; 256];
            let mut heap_raw = if row_bytes > stack_raw.len() {
                vec![0u8; row_bytes]
            } else {
                Vec::new()
            };
            let raw_buf: &mut [u8] = if row_bytes <= stack_raw.len() {
                &mut stack_raw[..row_bytes]
            } else {
                &mut heap_raw[..row_bytes]
            };
            for (slot, &row_id) in ids.iter().enumerate() {
                let dst_slice = &mut dst[slot * width..(slot + 1) * width];
                if let Some(cached) = cache.as_deref().and_then(|c| c.get_row(row_id)) {
                    dst_slice.copy_from_slice(cached);
                    continue;
                }
                let off = table.table_offset + (row_id as u64) * (row_bytes as u64);
                file.read_exact_at(raw_buf, off).map_err(err)?;
                table.format.decode_row(raw_buf, dst_slice);
            }
            Ok(())
        };

        if total_elems <= 2048 {
            let mut stack_out = [0u16; 2048];
            let dst = &mut stack_out[..total_elems];
            decode_inline_pread(dst)?;
            return MxArray::from_bfloat16(dst, &shape).map(Some);
        }

        let mut out = vec![0u16; total_elems];
        decode_inline_pread(&mut out)?;
        MxArray::from_bfloat16(&out, &shape).map(Some)
    }

    /// Gather a bounded lookup window, sharing duplicate rows. Decoded rows
    /// use the existing Store-owned LRU and its byte accounting, so no second
    /// cache is reserved. The gather stays lazy: the layer that consumes it
    /// submits the imports and dequantizations with its own graph instead of
    /// draining the GPU at the token start.
    pub fn lookup_rows(&mut self, name: &str, ids: &[usize]) -> Result<MxArray> {
        let (total_rows, width) = {
            let d = self.descriptor(name)?;
            (d.rows()?, d.width()?)
        };
        if ids.is_empty() || ids.iter().any(|&id| id >= total_rows) {
            return Err(err("Lookup window exceeds tensor or staging bounds"));
        }
        #[cfg(unix)]
        if !self.banks.contains_key(name)
            && let Some(arr) = self.lookup_rows_mmap_inline(name, ids, total_rows, width)?
        {
            return Ok(arr);
        }
        if super::super::cuda_qwen4_fast_enabled()
            && !self.banks.contains_key(name)
            && (self.plan.direct || total_rows > 1024)
        {
            // Deduplicate the full `ids` slice first, then chunk only unique
            // rows within MAX_READ_BYTES and 65,535 rows so duplicate rows
            // across C=4096..8192 prefill chunks (e.g. PLE 16*M = 65K..131K)
            // are never decoded or uploaded multiple times.
            let max_rows = ((MAX_READ_BYTES / ((width as u64).saturating_mul(4).max(1))) as usize)
                .clamp(1, 65535);
            return self.lookup_rows_cuda_batched(name, ids, max_rows);
        }
        // Automatically chunk large prefill windows (e.g. M = 4096..8192) so
        // each staging batch respects `MAX_READ_BYTES` and 65,536 rows without
        // failing large prefill chunks.
        let max_rows =
            ((MAX_READ_BYTES / ((width as u64).saturating_mul(4).max(1))) as usize).clamp(1, 65536);
        if ids.len() > max_rows {
            let mut parts = Vec::with_capacity(ids.len().div_ceil(max_rows));
            for chunk in ids.chunks(max_rows) {
                parts.push(self.lookup_rows_chunk(name, chunk)?);
            }
            return concatenate_bounded(parts);
        }
        self.lookup_rows_chunk(name, ids)
    }

    fn lookup_rows_chunk(&mut self, name: &str, ids: &[usize]) -> Result<MxArray> {
        // Single-row warm-LRU fast path (e.g. decode `embed_token`): avoids
        // `Tensor::clone()`, `HashMap`, and `Vec` allocations while preserving
        // exact lookup stats and LRU touch semantics.
        if ids.len() == 1 && !self.banks.contains_key(name) {
            let key = (name.to_owned(), ids[0], 1);
            if let Some(w) = self.cache.get(&key).cloned() {
                LookupStats::count(&self.lookup.lookups);
                if !self.protected.contains(&key) {
                    self.touch(key);
                }
                return w.dense_pending();
            }
        }

        // 1. Deduplicate `ids` in one pass into `unique_ids` and `order`.
        let mut unique_ids: Vec<usize> = Vec::with_capacity(ids.len());
        let mut order: Vec<i32> = Vec::with_capacity(ids.len());
        let mut identity = true;
        if ids.len() <= 32 {
            for (pos, &id) in ids.iter().enumerate() {
                let slot = if let Some(idx) = unique_ids.iter().position(|&u| u == id) {
                    identity = false;
                    idx as i32
                } else {
                    let slot = unique_ids.len() as i32;
                    if slot as usize != pos {
                        identity = false;
                    }
                    unique_ids.push(id);
                    slot
                };
                order.push(slot);
            }
        } else {
            let mut unique_map: HashMap<usize, i32> = HashMap::with_capacity(ids.len());
            for (pos, &id) in ids.iter().enumerate() {
                let slot = if let Some(&slot) = unique_map.get(&id) {
                    identity = false;
                    slot
                } else {
                    let slot = unique_ids.len() as i32;
                    if slot as usize != pos {
                        identity = false;
                    }
                    unique_ids.push(id);
                    unique_map.insert(id, slot);
                    slot
                };
                order.push(slot);
            }
        }

        // Fast path for tensors fully resident in `self.banks`: 1 take + 1 dequant
        // instead of per-row slice + dequant + N-way concat.
        if let Some(bank) = self.banks.get(name).cloned() {
            for _ in &unique_ids {
                LookupStats::count(&self.lookup.lookups);
            }
            if bank.scales.is_none() {
                let all_ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
                return bank
                    .values
                    .take(&MxArray::from_int32(&all_ids, &[all_ids.len() as i64])?, 0);
            }
            let uniq_i32: Vec<i32> = unique_ids.iter().map(|&id| id as i32).collect();
            let idx_arr = MxArray::from_int32(&uniq_i32, &[uniq_i32.len() as i64])?;
            let gathered = Weight {
                values: bank.values.take(&idx_arr, 0)?,
                dense_bf16: None,
                scales: bank
                    .scales
                    .as_ref()
                    .map(|s| s.take(&idx_arr, 0))
                    .transpose()?,
                biases: bank
                    .biases
                    .as_ref()
                    .map(|b| b.take(&idx_arr, 0))
                    .transpose()?,
                qlinear: None,
                ..(*bank).clone()
            };
            let dense = gathered.dense_pending()?;
            return if identity {
                Ok(dense)
            } else {
                dense.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
            };
        }

        // 2. Partition `unique_ids` into cached hits (grouped by `bank_id` for
        //    coalesced `bank.buffer.take`) and misses.
        let mut bank_hits: HashMap<u64, Vec<(usize, i32, MxArray)>> = HashMap::new();
        let mut bank_buffers: HashMap<u64, MxArray> = HashMap::new();
        let mut bank_order: Vec<u64> = Vec::new();
        let mut standalone_hits: Vec<(usize, MxArray)> = Vec::new();
        let mut hit_rows: Vec<usize> = Vec::new();
        let mut miss_ids: Vec<(usize, usize)> = Vec::new();
        let mut cache_key = (name.to_owned(), 0usize, 1usize);

        for (unique_slot, &row_id) in unique_ids.iter().enumerate() {
            LookupStats::count(&self.lookup.lookups);
            cache_key.1 = row_id;
            if let Some(w) = self.cache.get(&cache_key).cloned() {
                if !self.protected.contains(&cache_key) {
                    hit_rows.push(row_id);
                }
                if let Some(&bank_id) = self.row_bank.get(&cache_key)
                    && let Some(bank) = self.window_banks.get(&bank_id)
                    && let Some(&slot_in_bank) = bank.slots.get(&row_id)
                {
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        bank_buffers.entry(bank_id)
                    {
                        entry.insert(bank.buffer.clone());
                        bank_order.push(bank_id);
                    }
                    bank_hits.entry(bank_id).or_default().push((
                        unique_slot,
                        slot_in_bank,
                        w.values.clone(),
                    ));
                } else {
                    standalone_hits.push((unique_slot, w.dense_pending()?));
                }
            } else {
                LookupStats::count(&self.lookup.misses);
                miss_ids.push((unique_slot, row_id));
            }
        }

        // Touch hits before any eviction so rows hit by this window stay ahead
        // of stale entries from older windows.
        for row_id in hit_rows {
            self.touch((name.to_owned(), row_id, 1));
        }

        // 3. Batched raw-byte gather + ONE `import_bytes` + ONE `dense_pending()`
        //    for ALL `M = miss_ids.len()` misses.
        let miss_count = miss_ids.len();
        let mut fresh_opt: Option<MxArray> = None;

        if miss_count > 0 {
            let d = self.descriptor(name)?.clone();
            let row_bytes = d.row_bytes()? as usize;
            let total_raw_bytes = (miss_count as u64).saturating_mul(row_bytes as u64);

            // Check active memory budget and macOS growth headroom ONCE for the batch.
            if let Some(limit) =
                self.active_limit(crate::cache_limit::coordinator().registered_pool_bytes())
            {
                super::super::memory::check_active_memory_budget(
                    limit,
                    crate::array::memory::anonymous_active_memory,
                    crate::array::memory::clear_cache,
                    std::thread::sleep,
                )?;
            }
            super::super::memory::maintain_freelist(self.plan.physical_bytes);
            if cfg!(target_os = "macos") && self.growth_bytes >= 256 << 20 {
                super::super::memory::check_growth_headroom(self.plan.use_direct_turn_floor())?;
                self.growth_bytes = 0;
            }

            let mut raw_buf = vec![0u8; miss_count.saturating_mul(row_bytes)];

            // Pull any prefetched rows from `self.rows` via O(N) `take_many`.
            let mut need_read: Vec<(usize, usize)> = Vec::new();
            if let Some(fetcher) = self.rows.as_ref() {
                let keys: Vec<(String, usize)> = miss_ids
                    .iter()
                    .map(|&(_, row_id)| (name.to_string(), row_id))
                    .collect();
                let fetched = fetcher.take_many(&keys);
                for (miss_idx, (&(_, row_id), item)) in miss_ids.iter().zip(fetched).enumerate() {
                    match item {
                        Some((Ok(bytes), late)) if bytes.len() == row_bytes => {
                            LookupStats::count(if late {
                                &self.lookup.late
                            } else {
                                &self.lookup.prefetched
                            });
                            let dst = miss_idx * row_bytes;
                            raw_buf[dst..dst + row_bytes].copy_from_slice(&bytes);
                        }
                        other => {
                            if other.is_some() {
                                LookupStats::count(&self.lookup.late);
                            }
                            need_read.push((miss_idx, row_id));
                        }
                    }
                }
            } else {
                need_read.extend(
                    miss_ids
                        .iter()
                        .enumerate()
                        .map(|(miss_idx, &(_, row_id))| (miss_idx, row_id)),
                );
            }

            if !need_read.is_empty() {
                // Sort ascending by row_id (= ascending file offset) for sequential I/O.
                need_read.sort_unstable_by_key(|&(_, row_id)| row_id);

                #[cfg(not(test))]
                let allow_workers = true;
                #[cfg(test)]
                let allow_workers = self.row_readers;

                // Fast zero-syscall mmap gather when the tensor's shard is mapped
                // (e.g. `per_layer_token_embd.weight`): avoids `Fetcher` mutex /
                // condvar wakeups, `Job` heap allocations, and `pread` syscalls.
                #[cfg(unix)]
                if let Some(mapped) = self.mapped_files.get(&d.path).cloned() {
                    let mut fallback = Vec::new();
                    if need_read.len() <= 256 || !allow_workers {
                        for &(miss_idx, row_id) in &need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && let Some(src) = mapped.slice(offset, row_bytes)
                            {
                                let dst = miss_idx * row_bytes;
                                raw_buf[dst..dst + row_bytes].copy_from_slice(src);
                            } else {
                                fallback.push((miss_idx, row_id));
                            }
                        }
                    } else {
                        let mut ranges: Vec<(usize, u64)> = Vec::with_capacity(need_read.len());
                        for &(miss_idx, row_id) in &need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && mapped.slice(offset, row_bytes).is_some()
                            {
                                ranges.push((miss_idx, offset));
                            } else {
                                fallback.push((miss_idx, row_id));
                            }
                        }
                        if !ranges.is_empty() {
                            let mut scratch = vec![0u8; ranges.len().saturating_mul(row_bytes)];
                            let workers = 16usize.min(ranges.len().div_ceil(64)).max(1);
                            let chunk_rows = ranges.len().div_ceil(workers);
                            let mapped_ref = &mapped;
                            std::thread::scope(|scope| {
                                for (r_chunk, s_chunk) in ranges
                                    .chunks(chunk_rows)
                                    .zip(scratch.chunks_mut(chunk_rows * row_bytes))
                                {
                                    scope.spawn(move || {
                                        for (i, &(_, offset)) in r_chunk.iter().enumerate() {
                                            if let Some(src) = mapped_ref.slice(offset, row_bytes) {
                                                let off = i * row_bytes;
                                                s_chunk[off..off + row_bytes].copy_from_slice(src);
                                            }
                                        }
                                    });
                                }
                            });
                            for (i, &(miss_idx, _)) in ranges.iter().enumerate() {
                                let src = i * row_bytes;
                                let dst = miss_idx * row_bytes;
                                raw_buf[dst..dst + row_bytes]
                                    .copy_from_slice(&scratch[src..src + row_bytes]);
                            }
                        }
                    }
                    need_read = fallback;
                }

                if allow_workers && need_read.len() >= 32 {
                    if self.rows.is_none() {
                        self.rows = Some(
                            Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending))
                                .map_err(err)?,
                        );
                    }
                    let file = self.file(&d.path)?;
                    let path = self.path_arc(&d.path);
                    let mut jobs = Vec::with_capacity(need_read.len());
                    let mut keys = Vec::with_capacity(need_read.len());
                    for &(_, row_id) in &need_read {
                        let (offset, len) = d.range(row_id, 1)?;
                        let key = (name.to_string(), row_id);
                        jobs.push(Job {
                            key: key.clone(),
                            file: Arc::clone(&file),
                            path: Some(Arc::clone(&path)),
                            offset,
                            len: len as usize,
                        });
                        keys.push(key);
                    }
                    if let Some(fetcher) = self.rows.as_ref() {
                        fetcher.request(jobs);
                        let got = fetcher.take_many(&keys);
                        let mut fallback = Vec::new();
                        for (&(miss_idx, row_id), item) in need_read.iter().zip(got) {
                            match item {
                                Some((Ok(bytes), _)) if bytes.len() == row_bytes => {
                                    let dst = miss_idx * row_bytes;
                                    raw_buf[dst..dst + row_bytes].copy_from_slice(&bytes);
                                }
                                _ => fallback.push((miss_idx, row_id)),
                            }
                        }
                        need_read = fallback;
                    }
                }

                if !need_read.is_empty() {
                    let file = self.file(&d.path)?;
                    for (miss_idx, row_id) in need_read {
                        let dst = miss_idx * row_bytes;
                        read_row_into(&d, &file, row_id, &mut raw_buf[dst..dst + row_bytes])?;
                    }
                }
            }

            // ONE import + ONE lazy dequantization for all `M` misses.
            let fresh = d
                .import_bytes_with_cache(&raw_buf, miss_count, false)?
                .dense_pending()?;
            self.count_bytes_read(total_raw_bytes);

            let total_fresh_bytes = array_bytes(&fresh)?;
            let row_decoded_bytes = total_fresh_bytes / (miss_count as u64);
            self.growth_bytes += total_fresh_bytes;

            // 4. Exact LRU eviction & `WindowBank` insertion matching sequential
            //    per-row eviction semantics (preserving every `weights/tests.rs` invariant).
            let evict_target = self.cache_limit.saturating_sub(MAX_READ_BYTES * 3);
            let non_evictable = self
                .bank_bytes
                .saturating_add(self.slot_bytes)
                .saturating_add(self.protected_bytes);
            if non_evictable > evict_target {
                self.evict_to(evict_target)?;
            }
            let room = evict_target.saturating_sub(non_evictable);
            let max_surviving = room
                .checked_div(row_decoded_bytes)
                .map_or(miss_count, |n| n as usize + 1);
            let retain = miss_count.min(max_surviving);
            let dropped = miss_count - retain;
            let target_before =
                evict_target.saturating_sub((retain.saturating_sub(1) as u64) * row_decoded_bytes);
            self.evict_to(target_before)?;

            if dropped > 0 {
                self.lookup
                    .evicted_rows
                    .fetch_add(dropped as u64, Ordering::Relaxed);
                self.lookup
                    .evicted_row_bytes
                    .fetch_add((dropped as u64) * row_decoded_bytes, Ordering::Relaxed);
            }

            if retain == 1 {
                let (_, row_id) = miss_ids[miss_count - 1];
                let single = if miss_count == 1 {
                    fresh.clone()
                } else {
                    fresh
                        .slice_axis(0, (miss_count - 1) as i64, miss_count as i64)?
                        .deep_copy()?
                };
                let single_bytes = array_bytes(&single)?;
                let key = (name.to_string(), row_id, 1);
                self.cache.insert(
                    key,
                    Arc::new(Weight {
                        values: single,
                        dense_bf16: None,
                        scales: None,
                        biases: None,
                        group: 0,
                        bits: 0,
                        mode: String::new(),
                        q8_symmetric_128: false,
                        qlinear: None,
                    }),
                );
                self.cache_bytes += single_bytes;
                self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
            } else if retain > 1 {
                let bank_buf = if retain == miss_count {
                    fresh.clone()
                } else {
                    fresh
                        .slice_axis(0, dropped as i64, miss_count as i64)?
                        .deep_copy()?
                };
                let bank_bytes = array_bytes(&bank_buf)?;
                let bank_id = self.next_window_bank;
                self.next_window_bank += 1;
                let mut slots = HashMap::with_capacity(retain);
                for (i, &(_, row_id)) in miss_ids[dropped..].iter().enumerate() {
                    let key = (name.to_string(), row_id, 1);
                    let view = bank_buf.slice_axis(0, i as i64, i as i64 + 1)?;
                    self.cache.insert(
                        key.clone(),
                        Arc::new(Weight {
                            values: view,
                            dense_bf16: None,
                            scales: None,
                            biases: None,
                            group: 0,
                            bits: 0,
                            mode: String::new(),
                            q8_symmetric_128: false,
                            qlinear: None,
                        }),
                    );
                    self.row_bank.insert(key, bank_id);
                    slots.insert(row_id, i as i32);
                }
                self.window_banks.insert(
                    bank_id,
                    WindowBank {
                        bytes: bank_bytes,
                        views: retain,
                        buffer: bank_buf,
                        slots,
                    },
                );
                self.cache_bytes += bank_bytes;
                self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
            }

            // Re-touch every live row of this window in `unique_ids` order so
            // relative LRU recency between hits and misses matches sequential order.
            for &row_id in &unique_ids {
                cache_key.1 = row_id;
                if self.cache.contains_key(&cache_key) && !self.protected.contains(&cache_key) {
                    self.touch(cache_key.clone());
                }
            }

            fresh_opt = Some(fresh);
        }

        // 5. Bank-coalesced gather (ZERO 16k-input `concatenate_many`!).
        let hits_count = unique_ids.len() - miss_count;

        // Fast path A (cold prefill: 0 hits): `fresh` already holds all `U` unique rows in order.
        if hits_count == 0 {
            let fresh = fresh_opt.ok_or_else(|| err("Lookup missed all rows without batch"))?;
            return if identity {
                Ok(fresh)
            } else {
                fresh.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
            };
        }

        // Fast path B (all warm hits from 1 WindowBank, 0 misses, 0 standalone hits):
        if miss_count == 0 && standalone_hits.is_empty() && bank_order.len() == 1 {
            let bank_id = bank_order[0];
            let hit_list = &bank_hits[&bank_id];
            if hit_list.len() == 1 && order.len() == 1 {
                return Ok(hit_list[0].2.clone());
            }
            let mut slot_of_unique = vec![0i32; unique_ids.len()];
            for &(unique_slot, slot_in_bank, _) in hit_list {
                slot_of_unique[unique_slot] = slot_in_bank;
            }
            let bank_order_ids: Vec<i32> =
                order.iter().map(|&u| slot_of_unique[u as usize]).collect();
            let bank_buf = &bank_buffers[&bank_id];
            return bank_buf.take(
                &MxArray::from_int32(&bank_order_ids, &[bank_order_ids.len() as i64])?,
                0,
            );
        }

        // Fast path C (1 standalone hit, 0 misses, 0 banked hits, 1 output row):
        if miss_count == 0
            && bank_order.is_empty()
            && standalone_hits.len() == 1
            && order.len() == 1
        {
            return standalone_hits
                .pop()
                .map(|(_, view)| view)
                .ok_or_else(|| err("Lookup missing standalone hit"));
        }
        // General path: 1 `fresh` + 1 coalesced `take()` per multi-hit bank + standalone views.
        let mut parts: Vec<MxArray> = Vec::with_capacity(
            usize::from(fresh_opt.is_some()) + bank_order.len() + standalone_hits.len(),
        );
        let mut unique_pos = vec![0i32; unique_ids.len()];
        let mut offset = 0i32;

        if let Some(fresh) = fresh_opt {
            for (miss_idx, &(unique_slot, _)) in miss_ids.iter().enumerate() {
                unique_pos[unique_slot] = offset + miss_idx as i32;
            }
            offset += miss_count as i32;
            parts.push(fresh);
        }

        for bank_id in bank_order {
            let mut hit_list = bank_hits.remove(&bank_id).unwrap_or_default();
            if hit_list.len() == 1 {
                if let Some((unique_slot, _, view)) = hit_list.pop() {
                    unique_pos[unique_slot] = offset;
                    offset += 1;
                    parts.push(view);
                }
            } else if !hit_list.is_empty() {
                let bank_slots: Vec<i32> = hit_list.iter().map(|&(_, s, _)| s).collect();
                let bank_buf = &bank_buffers[&bank_id];
                let gathered = bank_buf.take(
                    &MxArray::from_int32(&bank_slots, &[bank_slots.len() as i64])?,
                    0,
                )?;
                for (j, &(unique_slot, _, _)) in hit_list.iter().enumerate() {
                    unique_pos[unique_slot] = offset + j as i32;
                }
                offset += hit_list.len() as i32;
                parts.push(gathered);
            }
        }

        for (unique_slot, view) in standalone_hits {
            unique_pos[unique_slot] = offset;
            offset += 1;
            parts.push(view);
        }

        let window = concatenate_bounded(parts)?;
        let final_order: Vec<i32> = order.iter().map(|&u| unique_pos[u as usize]).collect();
        if final_order.len() == offset as usize
            && final_order.iter().enumerate().all(|(i, &p)| p == i as i32)
        {
            Ok(window)
        } else {
            window.take(
                &MxArray::from_int32(&final_order, &[final_order.len() as i64])?,
                0,
            )
        }
    }

    /// CUDA batched row gather: deduplicates the full `ids` slice first,
    /// collects raw quantized bytes for every unique row (from the host raw-row
    /// cache via `&str` lookup, parallel `Fetcher::take_many`, or ascending
    /// pread), packs unique rows into bounded chunks of at most `max_rows`, and
    /// runs `import_bytes` + GPU `dequantize` only on unique rows.
    fn lookup_rows_cuda_batched(
        &mut self,
        name: &str,
        ids: &[usize],
        max_rows: usize,
    ) -> Result<MxArray> {
        let d = self.descriptor(name)?.clone();
        let row_bytes = d.row_bytes()? as usize;
        let max_rows = max_rows.max(1);

        let init_cap = ids.len().min(65536);
        let mut unique_map: HashMap<usize, i32> = HashMap::with_capacity(init_cap);
        let mut unique_ids: Vec<usize> = Vec::with_capacity(init_cap);
        let mut order: Vec<i32> = Vec::with_capacity(ids.len());
        let mut identity = true;
        for (pos, &id) in ids.iter().enumerate() {
            let slot = if let Some(&slot) = unique_map.get(&id) {
                identity = false;
                slot
            } else {
                let slot = i32::try_from(unique_ids.len())
                    .map_err(|_| err("CUDA batched lookup unique row count exceeds i32"))?;
                if slot as usize != pos {
                    identity = false;
                }
                unique_ids.push(id);
                unique_map.insert(id, slot);
                slot
            };
            order.push(slot);
        }

        let num_unique = unique_ids.len();
        let num_chunks = num_unique.div_ceil(max_rows);
        let mut flats: Vec<(usize, Vec<u8>)> = (0..num_chunks)
            .map(|c| {
                let start = c * max_rows;
                let chunk_rows = (num_unique - start).min(max_rows);
                (chunk_rows, vec![0u8; chunk_rows.saturating_mul(row_bytes)])
            })
            .collect();

        let mut missing: Vec<(usize, usize)> = Vec::new();
        for (slot, &row_id) in unique_ids.iter().enumerate() {
            LookupStats::count(&self.lookup.lookups);
            if let Some(entry) = raw_row_get_mut(&mut self.cuda_raw_rows, name, row_id)
                && entry.bytes.len() == row_bytes
            {
                entry.referenced = true;
                let c = slot / max_rows;
                let off = (slot % max_rows) * row_bytes;
                flats[c].1[off..off + row_bytes].copy_from_slice(&entry.bytes);
            } else {
                LookupStats::count(&self.lookup.misses);
                missing.push((slot, row_id));
            }
        }

        if !missing.is_empty() {
            let fetched = if let Some(fetcher) = self.rows.as_ref() {
                let keys: Vec<(String, usize)> = missing
                    .iter()
                    .map(|&(_, row_id)| (name.to_string(), row_id))
                    .collect();
                Some(fetcher.take_many(&keys))
            } else {
                None
            };

            let mut need_read: Vec<(usize, usize)> = Vec::new();
            let raw_limit = self.cuda_raw_rows_budget();

            let mut ready_rows: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(missing.len());
            if let Some(fetched) = fetched {
                for (&(slot, row_id), item) in missing.iter().zip(fetched) {
                    match item {
                        Some((Ok(bytes), late)) if bytes.len() == row_bytes => {
                            LookupStats::count(if late {
                                &self.lookup.late
                            } else {
                                &self.lookup.prefetched
                            });
                            ready_rows.push((slot, row_id, bytes));
                        }
                        other => {
                            if other.is_some() {
                                LookupStats::count(&self.lookup.late);
                            }
                            need_read.push((slot, row_id));
                        }
                    }
                }
            } else {
                need_read.extend_from_slice(&missing);
            }

            if !need_read.is_empty() {
                need_read.sort_unstable_by_key(|&(_, row_id)| row_id);
                #[cfg(not(test))]
                let allow_workers = true;
                #[cfg(test)]
                let allow_workers = self.row_readers;

                #[cfg(unix)]
                if let Some(mapped) = self.mapped_files.get(&d.path).cloned() {
                    let mut fallback = Vec::new();
                    if need_read.len() <= 256 || !allow_workers {
                        for (slot, row_id) in need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && let Some(src) = mapped.slice(offset, row_bytes)
                            {
                                ready_rows.push((slot, row_id, src.to_vec()));
                            } else {
                                fallback.push((slot, row_id));
                            }
                        }
                    } else {
                        let mut ranges: Vec<(usize, usize, u64)> =
                            Vec::with_capacity(need_read.len());
                        for (slot, row_id) in need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && mapped.slice(offset, row_bytes).is_some()
                            {
                                ranges.push((slot, row_id, offset));
                            } else {
                                fallback.push((slot, row_id));
                            }
                        }
                        if !ranges.is_empty() {
                            let mut scratch = vec![0u8; ranges.len().saturating_mul(row_bytes)];
                            let workers = 16usize.min(ranges.len().div_ceil(64)).max(1);
                            let chunk_rows = ranges.len().div_ceil(workers);
                            let mapped_ref = &mapped;
                            std::thread::scope(|scope| {
                                for (r_chunk, s_chunk) in ranges
                                    .chunks(chunk_rows)
                                    .zip(scratch.chunks_mut(chunk_rows * row_bytes))
                                {
                                    scope.spawn(move || {
                                        for (i, &(_, _, offset)) in r_chunk.iter().enumerate() {
                                            if let Some(src) = mapped_ref.slice(offset, row_bytes) {
                                                let off = i * row_bytes;
                                                s_chunk[off..off + row_bytes].copy_from_slice(src);
                                            }
                                        }
                                    });
                                }
                            });
                            for (i, &(slot, row_id, _)) in ranges.iter().enumerate() {
                                let src = i * row_bytes;
                                ready_rows.push((
                                    slot,
                                    row_id,
                                    scratch[src..src + row_bytes].to_vec(),
                                ));
                            }
                        }
                    }
                    need_read = fallback;
                }

                if allow_workers && need_read.len() >= 8 {
                    if self.rows.is_none() {
                        self.rows = Some(
                            Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending))
                                .map_err(err)?,
                        );
                    }
                    let file = self.file(&d.path)?;
                    let path = self.path_arc(&d.path);
                    let mut jobs = Vec::with_capacity(need_read.len());
                    let mut keys = Vec::with_capacity(need_read.len());
                    for &(_, row_id) in &need_read {
                        let (offset, len) = d.range(row_id, 1)?;
                        let key = (name.to_string(), row_id);
                        jobs.push(Job {
                            key: key.clone(),
                            file: Arc::clone(&file),
                            path: Some(Arc::clone(&path)),
                            offset,
                            len: len as usize,
                        });
                        keys.push(key);
                    }
                    if let Some(fetcher) = self.rows.as_ref() {
                        fetcher.request(jobs);
                        let got = fetcher.take_many(&keys);
                        let mut fallback = Vec::new();
                        for (&(slot, row_id), item) in need_read.iter().zip(got) {
                            match item {
                                Some((Ok(bytes), _)) if bytes.len() == row_bytes => {
                                    ready_rows.push((slot, row_id, bytes));
                                }
                                _ => fallback.push((slot, row_id)),
                            }
                        }
                        need_read = fallback;
                    }
                }
                if !need_read.is_empty() {
                    let file = self.file(&d.path)?;
                    for (slot, row_id) in need_read {
                        let bytes = d.read_rows(&file, row_id, 1)?;
                        ready_rows.push((slot, row_id, bytes));
                    }
                }
            }

            let total_read_bytes = (ready_rows.len() as u64).saturating_mul(row_bytes as u64);
            self.count_bytes_read(total_read_bytes);

            for (slot, row_id, bytes) in ready_rows {
                let c = slot / max_rows;
                let off = (slot % max_rows) * row_bytes;
                flats[c].1[off..off + row_bytes].copy_from_slice(&bytes);
                self.insert_cuda_raw_row(name, row_id, bytes, raw_limit);
            }
        }

        let dense = if flats.len() == 1 {
            let (chunk_rows, flat) = &flats[0];
            d.import_bytes_with_cache(flat, *chunk_rows, false)?
                .dense_pending()?
        } else {
            let mut parts = Vec::with_capacity(flats.len());
            for (chunk_rows, flat) in &flats {
                parts.push(
                    d.import_bytes_with_cache(flat, *chunk_rows, false)?
                        .dense_pending()?,
                );
            }
            MxArray::concatenate_many(parts.iter().collect(), Some(0))?
        };
        if identity {
            Ok(dense)
        } else {
            dense.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
        }
    }

    /// Effective host-RAM byte cap for `cuda_raw_rows`: uses the memory plan's
    /// dedicated `row_cache_bytes` share when planned (clamped by `cache_limit`
    /// if lower), or `cache_limit` directly when unplanned.
    fn cuda_raw_rows_budget(&self) -> u64 {
        let effective = match self.store_plan.map(|plan| plan.row_cache_bytes) {
            Some(row_bytes) if row_bytes > 0 && self.cache_limit > 0 => {
                row_bytes.min(self.cache_limit)
            }
            Some(row_bytes) if row_bytes > 0 => row_bytes,
            _ => self.cache_limit,
        };
        cuda_raw_rows_limit(effective)
    }

    /// Insert one raw quantized row into the host-RAM CUDA row cache, using
    /// O(1) CLOCK (second-chance) eviction whenever inserting `bytes` would
    /// exceed `raw_limit`.
    fn insert_cuda_raw_row(&mut self, name: &str, row_id: usize, bytes: Vec<u8>, raw_limit: u64) {
        let b = bytes.len() as u64;
        if b == 0 || b > raw_limit {
            return;
        }
        let mismatched_len =
            if let Some(existing) = raw_row_get_mut(&mut self.cuda_raw_rows, name, row_id) {
                if existing.bytes.len() == bytes.len() {
                    existing.referenced = true;
                    return;
                }
                Some(existing.bytes.len() as u64)
            } else {
                None
            };
        if let Some(old_len) = mismatched_len {
            let _ = self.cuda_raw_rows.remove(&(name.to_string(), row_id));
            self.cuda_raw_rows_bytes = self.cuda_raw_rows_bytes.saturating_sub(old_len);
        }
        while self.cuda_raw_rows_bytes.saturating_add(b) > raw_limit {
            let Some(evict) = self.cuda_raw_rows_order.pop_front() else {
                // Defensive resync if the clock ring ever emptied unexpectedly.
                self.cuda_raw_rows_bytes = self
                    .cuda_raw_rows
                    .values()
                    .map(|e| e.bytes.len() as u64)
                    .sum();
                break;
            };
            let give_second_chance = self.cuda_raw_rows.get_mut(&evict).map(|entry| {
                if entry.referenced {
                    entry.referenced = false;
                    true
                } else {
                    false
                }
            });
            match give_second_chance {
                Some(true) => {
                    self.cuda_raw_rows_order.push_back(evict);
                }
                Some(false) => {
                    if let Some(old) = self.cuda_raw_rows.remove(&evict) {
                        self.cuda_raw_rows_bytes = self
                            .cuda_raw_rows_bytes
                            .saturating_sub(old.bytes.len() as u64);
                    }
                }
                None => {}
            }
        }
        let key = (name.to_string(), row_id);
        self.cuda_raw_rows.insert(
            key.clone(),
            RawRowEntry {
                bytes,
                referenced: false,
            },
        );
        self.cuda_raw_rows_order.push_back(key);
        self.cuda_raw_rows_bytes = self.cuda_raw_rows_bytes.saturating_add(b);
    }

    /// Fast single-table row prefetch: checks `self.banks`, the hot decoded
    /// LRU, and the CUDA raw-row cache via zero-allocation `&str` lookups
    /// before allocating dedup/job structures or touching the 32-thread
    /// `Fetcher`, returning immediately on warm hits.
    pub fn prefetch_table_rows(&mut self, name: &str, rows: &[usize]) -> Result<()> {
        #[cfg(test)]
        if !self.row_readers {
            return Ok(());
        }
        if rows.is_empty() || self.skips_row_prefetch(name) {
            return Ok(());
        }
        let has_cuda_raw = !self.cuda_raw_rows.is_empty();
        let mut first_miss = None;
        for (idx, &row) in rows.iter().enumerate() {
            if cache_contains(&self.cache, name, row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, row))
            {
                continue;
            }
            first_miss = Some(idx);
            break;
        }
        let Some(first_miss) = first_miss else {
            return Ok(());
        };
        let d = self.descriptor(name)?.clone();
        let file = self.file(&d.path)?;
        let path = self.path_arc(&d.path);
        let rem = &rows[first_miss..];
        let mut seen = HashSet::with_capacity(rem.len().min(65536));
        let mut jobs = Vec::with_capacity(rem.len().min(65536));
        for &row in rem {
            if !seen.insert(row)
                || cache_contains(&self.cache, name, row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, row))
            {
                continue;
            }
            let (offset, len) = d.range(row, 1)?;
            jobs.push(Job {
                key: (name.to_owned(), row),
                file: Arc::clone(&file),
                path: Some(Arc::clone(&path)),
                offset,
                len: len as usize,
            });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        // One ascending sweep per table instead of a random walk of the
        // checkpoint: the rows of a window are read in file order.
        jobs.sort_by_key(|job| (Arc::as_ptr(&job.file) as usize, job.offset));
        if self.rows.is_none() {
            self.rows =
                Some(Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending)).map_err(err)?);
        }
        if let Some(fetcher) = &self.rows {
            fetcher.request(jobs);
        }
        Ok(())
    }

    /// Alias for [`Self::prefetch_table_rows`], kept for internal callers
    /// invoking single-table prefetch under its CUDA branch name.
    #[allow(dead_code)]
    pub(in super::super) fn prefetch_tensor_rows(
        &mut self,
        name: &str,
        rows: &[usize],
    ) -> Result<()> {
        self.prefetch_table_rows(name, rows)
    }

    /// Start reading rows `(tensor, row)` on the reader threads; rows the
    /// LRU or a bank already holds are skipped. `read_impl` takes the bytes
    /// when it imports the row.
    pub fn prefetch_rows(&mut self, keys: &[(String, usize)]) -> Result<()> {
        #[cfg(test)]
        if !self.row_readers {
            return Ok(());
        }
        if keys.is_empty() {
            return Ok(());
        }
        let has_cuda_raw = !self.cuda_raw_rows.is_empty();
        let mut first_miss = None;
        for (idx, (name, row)) in keys.iter().enumerate() {
            if self.skips_row_prefetch(name)
                || cache_contains(&self.cache, name, *row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, *row))
            {
                continue;
            }
            first_miss = Some(idx);
            break;
        }
        let Some(first_miss) = first_miss else {
            return Ok(());
        };
        let rem = &keys[first_miss..];
        let mut seen = HashSet::with_capacity(rem.len());
        let mut jobs = Vec::with_capacity(rem.len());
        let mut last_table: Option<(
            &str,
            super::Tensor,
            Arc<std::fs::File>,
            Arc<std::path::PathBuf>,
        )> = None;
        for (name, row) in rem {
            if !seen.insert((name.as_str(), *row))
                || self.skips_row_prefetch(name)
                || cache_contains(&self.cache, name, *row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, *row))
            {
                continue;
            }
            let reuse = last_table
                .as_ref()
                .is_some_and(|(cached_name, _, _, _)| *cached_name == name.as_str());
            if !reuse {
                let d = self.descriptor(name)?.clone();
                let file = self.file(&d.path)?;
                let path = self.path_arc(&d.path);
                last_table = Some((name.as_str(), d, file, path));
            }
            let Some((_, d, file, path)) = last_table.as_ref() else {
                continue;
            };
            let (offset, len) = d.range(*row, 1)?;
            jobs.push(Job {
                key: (name.clone(), *row),
                file: Arc::clone(file),
                path: Some(Arc::clone(path)),
                offset,
                len: len as usize,
            });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        // One ascending sweep per table instead of a random walk of the
        // checkpoint: the rows of a window are read in file order.
        jobs.sort_by_key(|job| (Arc::as_ptr(&job.file) as usize, job.offset));
        if self.rows.is_none() {
            self.rows =
                Some(Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending)).map_err(err)?);
        }
        if let Some(fetcher) = &self.rows {
            fetcher.request(jobs);
        }
        Ok(())
    }

    /// Finish the reads in flight, then stop the reader threads: the rows
    /// they fetched stay ready, a row requested later is read late.
    #[cfg(test)]
    pub(in crate::models) fn pause_rows(&mut self) {
        if let Some(fetcher) = &mut self.rows {
            fetcher.wait_idle();
            fetcher.pause();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::DType;
    use crate::engine::memory_plan::StorePlan;
    use std::path::PathBuf;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("qwen4-lookup-{label}-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_q5_1_rows_gguf(dir: &std::path::Path, rows: usize) -> PathBuf {
        let path = dir.join("rows.gguf");
        let name = "token_embd.weight";
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let arch = "general.architecture";
        b.extend((arch.len() as u64).to_le_bytes());
        b.extend(arch.bytes());
        b.extend(8u32.to_le_bytes());
        let val = "qwen4exp";
        b.extend((val.len() as u64).to_le_bytes());
        b.extend(val.bytes());
        b.extend((name.len() as u64).to_le_bytes());
        b.extend(name.bytes());
        b.extend(2u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend((rows as u64).to_le_bytes());
        b.extend(7u32.to_le_bytes()); // Q5_1: 24 bytes/row for width 32
        b.extend(0u64.to_le_bytes());
        while !b.len().is_multiple_of(32) {
            b.push(0);
        }
        for row in 0..rows {
            b.extend(half::f16::from_f32(0.015625).to_bits().to_le_bytes());
            b.extend(half::f16::from_f32(-0.25).to_bits().to_le_bytes());
            b.extend(((row as u32).wrapping_mul(7919)).to_le_bytes());
            b.extend([(row & 0xff) as u8; 16]);
        }
        std::fs::write(&path, &b).unwrap();
        path
    }

    #[test]
    fn cuda_raw_rows_limit_scales_budget_cleanly() {
        const MIB: u64 = 1 << 20;
        // Unbounded (0) defaults to 256 MiB.
        assert_eq!(cuda_raw_rows_limit(0), 256 * MIB);
        // Tiny budgets (< 16 MiB) are respected verbatim so tight tests evict cleanly.
        assert_eq!(cuda_raw_rows_limit(96), 96);
        assert_eq!(cuda_raw_rows_limit(MIB), MIB);
        assert_eq!(cuda_raw_rows_limit(4 * MIB), 4 * MIB);
        assert_eq!(cuda_raw_rows_limit(16 * MIB), 16 * MIB);
        // Just above 16 MiB keeps the 16 MiB floor until 75% exceeds it.
        assert_eq!(cuda_raw_rows_limit(20 * MIB), 16 * MIB);
        assert_eq!(cuda_raw_rows_limit(24 * MIB), 18 * MIB);
        assert_eq!(cuda_raw_rows_limit(512 * MIB), 384 * MIB);
        assert_eq!(cuda_raw_rows_limit(1024 * MIB), 768 * MIB);
        // Spark row_cache_bytes = 1,664 MiB and higher budgets cap at 768 MiB without overflowing.
        assert_eq!(cuda_raw_rows_limit(1664 * MIB), 768 * MIB);
        assert_eq!(cuda_raw_rows_limit(2048 * MIB), 768 * MIB);
        assert_eq!(cuda_raw_rows_limit(8192 * MIB), 768 * MIB);
        assert_eq!(cuda_raw_rows_limit(u64::MAX), 768 * MIB);
    }

    #[test]
    fn cuda_raw_rows_budget_respects_store_plan_and_cache_limit() {
        const MIB: u64 = 1 << 20;
        let dir = TempDir::new("budget");
        let path = write_q5_1_rows_gguf(&dir.0, 8);
        let mut store = Store::open_fixture(&path, Some(&dir.0)).unwrap();

        // Planned store on Spark: cache_limit = fixed + experts + row_cache (~82.5 GiB),
        // row_cache_bytes = 1,664 MiB -> raw cache caps at 768 MiB.
        store.set_store_plan(
            StorePlan {
                whole: true,
                expert_cap_bytes: 76 << 30,
                row_cache_bytes: 1664 * MIB,
            },
            5 << 30,
        );
        assert_eq!(store.cuda_raw_rows_budget(), 768 * MIB);

        // Tighter planned row_cache_bytes (e.g. 384 MiB) never overshoots its share.
        store.set_store_plan(
            StorePlan {
                whole: false,
                expert_cap_bytes: 20 << 30,
                row_cache_bytes: 384 * MIB,
            },
            5 << 30,
        );
        assert_eq!(store.cuda_raw_rows_budget(), 288 * MIB);

        // Explicit small cache_limit overrides a larger store_plan.
        store.set_cache_limit(192);
        assert_eq!(store.cuda_raw_rows_budget(), 192);

        // Unplanned store uses cache_limit directly.
        store.store_plan = None;
        store.set_cache_limit(1664 * MIB);
        assert_eq!(store.cuda_raw_rows_budget(), 768 * MIB);
        store.set_cache_limit(0);
        assert_eq!(store.cuda_raw_rows_budget(), 256 * MIB);
    }

    #[test]
    fn cuda_raw_rows_clock_eviction_keeps_hot_rows_and_tracks_bytes() {
        let dir = TempDir::new("clock");
        let path = write_q5_1_rows_gguf(&dir.0, 12);
        let mut store = Store::open_fixture(&path, Some(&dir.0)).unwrap();
        let name = "token_embd.weight";
        let d = store.descriptor(name).unwrap().clone();
        let row_bytes = d.row_bytes().unwrap() as usize;
        assert_eq!(row_bytes, 24);

        // Capacity = exactly 4 rows (96 bytes).
        let cap_bytes = (4 * row_bytes) as u64;
        store.set_cache_limit(cap_bytes);
        assert_eq!(store.cuda_raw_rows_budget(), cap_bytes);

        let check_values = |actual: &MxArray, ids: &[usize]| {
            let expected: Vec<MxArray> = ids
                .iter()
                .map(|&id| d.import_rows(id, 1).unwrap().dense().unwrap())
                .collect();
            let expected = MxArray::concatenate_many(expected.iter().collect(), Some(0))
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let got = actual
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            assert_eq!(got, expected, "decoded mismatch for ids {ids:?}");
        };

        let check_accounting = |store: &Store| {
            let sum: u64 = store
                .cuda_raw_rows
                .values()
                .map(|e| e.bytes.len() as u64)
                .sum();
            assert_eq!(store.cuda_raw_rows_bytes, sum);
            assert!(store.cuda_raw_rows_bytes <= cap_bytes);
            assert_eq!(store.cuda_raw_rows_order.len(), store.cuda_raw_rows.len());
        };

        // 1. Fill cache to capacity with [0, 1, 2, 3].
        let batch0 = store
            .lookup_rows_cuda_batched(name, &[0, 1, 2, 3], 65535)
            .unwrap();
        check_values(&batch0, &[0, 1, 2, 3]);
        check_accounting(&store);
        assert_eq!(store.cuda_raw_rows.len(), 4);
        assert_eq!(store.cuda_raw_rows_bytes, cap_bytes);
        assert_eq!(store.lookup.misses(), 4);

        // 2. Hit row 0 -> marks row 0 referenced without incrementing misses.
        let hit0 = store
            .lookup_rows_cuda_batched(name, &[0, 0], 65535)
            .unwrap();
        check_values(&hit0, &[0, 0]);
        assert_eq!(store.lookup.misses(), 4);
        assert!(store.cuda_raw_rows[&(name.to_string(), 0)].referenced);

        // 3. Insert 2 cold rows [4, 5]: CLOCK gives row 0 a second chance and
        //    evicts unreferenced cold rows 1 and 2 instead.
        let batch1 = store
            .lookup_rows_cuda_batched(name, &[4, 5], 65535)
            .unwrap();
        check_values(&batch1, &[4, 5]);
        check_accounting(&store);
        assert!(
            raw_row_contains(&store.cuda_raw_rows, name, 0),
            "hot row 0 must survive CLOCK eviction"
        );
        assert!(
            !store.cuda_raw_rows[&(name.to_string(), 0)].referenced,
            "second chance clears the reference bit"
        );
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 1));
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 2));
        assert!(raw_row_contains(&store.cuda_raw_rows, name, 3));
        assert!(raw_row_contains(&store.cuda_raw_rows, name, 4));
        assert!(raw_row_contains(&store.cuda_raw_rows, name, 5));
        assert_eq!(store.lookup.misses(), 6);

        // 4. Touch row 0 again, then overflow with 3 cold rows [6, 7, 8]:
        //    unreferenced rows 3, 4, 5 are evicted while hot row 0 still survives.
        let hit0_again = store.lookup_rows_cuda_batched(name, &[0], 65535).unwrap();
        check_values(&hit0_again, &[0]);
        assert_eq!(store.lookup.misses(), 6);
        let batch2 = store
            .lookup_rows_cuda_batched(name, &[6, 7, 8], 65535)
            .unwrap();
        check_values(&batch2, &[6, 7, 8]);
        check_accounting(&store);
        assert!(raw_row_contains(&store.cuda_raw_rows, name, 0));
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 3));
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 4));
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 5));
        assert_eq!(store.cuda_raw_rows.len(), 4);

        // 5. Stop touching row 0 and flood with 4 fresh rows [9, 10, 11, 1]:
        //    row 0 is now cold and gets evicted cleanly (no permanent pinning).
        let batch3 = store
            .lookup_rows_cuda_batched(name, &[9, 10, 11, 1], 65535)
            .unwrap();
        check_values(&batch3, &[9, 10, 11, 1]);
        check_accounting(&store);
        assert!(!raw_row_contains(&store.cuda_raw_rows, name, 0));
        assert_eq!(store.cuda_raw_rows.len(), 4);
        assert_eq!(store.cuda_raw_rows_bytes, cap_bytes);
    }
}

#[cfg(test)]
mod stage1d_lookup_tests {
    use super::*;
    use crate::array::DType;
    use std::path::Path;

    #[test]
    fn prefetch_table_rows_warm_lru_skips_fetcher_and_preserves_cold_miss_and_touch() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/model.gguf");
        let mut store = Store::open_fixture(&path, None).unwrap();
        let name = "per_layer_token_embd.weight";
        let total = store.descriptor(name).unwrap().rows().unwrap();
        let ids: Vec<usize> = (0..16).map(|h| (h * 37 + 5) % total).collect();

        // Populate warm LRU without spawning background row readers.
        let cold = store.lookup_rows(name, &ids).unwrap();
        assert!(
            store.rows.is_none(),
            "small cold lookup (<32 rows) does not spawn Fetcher"
        );
        let cold_f32 = cold.astype(DType::Float32).unwrap().to_float32().unwrap();

        // Warm-LRU prefetch must return immediately without spawning Fetcher.
        store.prefetch_table_rows(name, &ids).unwrap();
        assert!(
            store.rows.is_none(),
            "warm-LRU prefetch_table_rows must not spawn or queue to Fetcher"
        );

        // Single-row warm fast path must match bits and advance LRU recency.
        let lookups_before = store.lookup.lookups();
        let misses_before = store.lookup.misses();
        let single_key = (name.to_owned(), ids[0], 1usize);
        let stamp_before = store.recency[&single_key];
        let single = store.lookup_rows(name, &[ids[0]]).unwrap();
        assert_eq!(store.lookup.lookups(), lookups_before + 1);
        assert_eq!(store.lookup.misses(), misses_before);
        assert!(
            store.recency[&single_key] > stamp_before,
            "single-row warm fast path must touch LRU recency"
        );
        let width = store.descriptor(name).unwrap().width().unwrap();
        let single_f32 = single.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(&*single_f32, &cold_f32[..width]);

        // Evict LRU and confirm cold-miss prefetch spawns Fetcher and returns exact bits.
        store.evict_to(0).unwrap();
        store.prefetch_table_rows(name, &ids).unwrap();
        assert!(
            store.rows.is_some(),
            "cold-miss prefetch_table_rows must queue reads to Fetcher"
        );
        let refetched = store.lookup_rows(name, &ids).unwrap();
        let refetched_f32 = refetched
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(&*refetched_f32, &*cold_f32);
    }

    #[cfg(unix)]
    #[test]
    fn mapped_file_handles_empty_bounds_and_lookup_rows_matches_pread_bit_for_bit() {
        let dir = std::env::temp_dir().join(format!("qwen4-mmap-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        // 0-length file returns Ok(None) safely.
        let empty = dir.join("empty.bin");
        std::fs::write(&empty, b"").unwrap();
        assert!(super::super::MappedFile::open(&empty).unwrap().is_none());

        // Bounds checks on a small file.
        let small = dir.join("small.bin");
        std::fs::write(&small, b"0123456789abcdef").unwrap();
        let mapped = super::super::MappedFile::open(&small).unwrap().unwrap();
        assert_eq!(mapped.len(), 16);
        assert_eq!(mapped.slice(4, 6), Some(&b"456789"[..]));
        assert_eq!(mapped.slice(12, 5), None);
        assert_eq!(mapped.slice(u64::MAX, 1), None);
        // Page-aligned madvise helpers safely handle in-bounds, empty, and out-of-bounds ranges.
        mapped.advise_random(0, 16);
        mapped.advise_random(100, 16);
        mapped.advise_willneed(&[(0, 4), (4, 6), (12, 100), (u64::MAX, 4), (2, 0)]);

        // Parity against `pread` on real GGUF PLE fixture: small decode batch (<=256)
        // AND large prefill batch (>256) with zero Fetcher spawn.
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/model.gguf");
        let mut mmap_store = Store::open_fixture(&path, None).unwrap();
        let mut pread_store = Store::open_fixture(&path, None).unwrap();
        let name = "per_layer_token_embd.weight";
        let ple_path = mmap_store.descriptor(name).unwrap().path.clone();
        assert!(
            mmap_store.mapped_files.contains_key(&ple_path),
            "PLE GGUF shard must be mmap-backed on Unix"
        );
        // Strip mmap on control store so it strictly uses Fetcher/pread.
        pread_store.mapped_files.clear();

        let total = mmap_store.descriptor(name).unwrap().rows().unwrap();
        let small_ids: Vec<usize> = (0..16).map(|i| (i * 53 + 7) % total).collect();
        let mmap_small = mmap_store.lookup_rows(name, &small_ids).unwrap();
        let pread_small = pread_store.lookup_rows(name, &small_ids).unwrap();
        assert!(
            mmap_store.rows.is_none(),
            "mmap small batch must not spawn Fetcher"
        );
        assert_eq!(
            &*mmap_small
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap(),
            &*pread_small
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap(),
            "mmap small lookup_rows must match pread bit-for-bit"
        );

        // Explicit > 256 unique-row GGUF exercises the parallel mmap gather path (>256 rows)
        // and verifies bit-for-bit parity against `pread` without spawning `Fetcher`.
        let big_ple = dir.join("big-ple.gguf");
        {
            const ROWS: usize = 320;
            const WIDTH: usize = 32;
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            let string = |buf: &mut Vec<u8>, s: &str| {
                buf.extend((s.len() as u64).to_le_bytes());
                buf.extend(s.bytes());
            };
            string(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            string(&mut b, "qwen4exp");
            string(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend((WIDTH as u64).to_le_bytes());
            b.extend((ROWS as u64).to_le_bytes());
            b.extend(7u32.to_le_bytes()); // Q5_1: 24 B / 32 vals
            b.extend(0u64.to_le_bytes());
            while !b.len().is_multiple_of(32) {
                b.push(0);
            }
            for row in 0..ROWS as u32 {
                b.extend(half::f16::from_f32(0.015625).to_bits().to_le_bytes());
                b.extend(half::f16::from_f32(-0.25).to_bits().to_le_bytes());
                b.extend((row.wrapping_mul(7919)).to_le_bytes());
                b.extend([row as u8; 16]);
            }
            std::fs::write(&big_ple, b).unwrap();
        }
        let mut big_mmap = Store::open_fixture(&big_ple, Some(&dir)).unwrap();
        let mut big_pread = Store::open_fixture(&big_ple, Some(&dir)).unwrap();
        let big_path = big_mmap.descriptor(name).unwrap().path.clone();
        assert!(big_mmap.mapped_files.contains_key(&big_path));
        big_pread.mapped_files.clear();
        // 300 distinct rows (> 256) in shuffled order with duplicates.
        let mut big_ids: Vec<usize> = (0..300).map(|i| (i * 19 + 5) % 320).collect();
        big_ids.push(big_ids[0]);
        big_ids.push(big_ids[150]);
        let got_big = big_mmap.lookup_rows(name, &big_ids).unwrap();
        let want_big = big_pread.lookup_rows(name, &big_ids).unwrap();
        assert!(
            big_mmap.rows.is_none(),
            "parallel mmap gather (>256 rows) must not spawn Fetcher"
        );
        assert_eq!(
            &*got_big
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap(),
            &*want_big
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap(),
            "parallel mmap gather (>256 rows) must match pread bit-for-bit"
        );
    }

    #[cfg(unix)]
    #[test]
    fn direct_mmap_iq4nl_matches_kquant_dequantize_bit_for_bit_across_ar_and_prefill() {
        let dir =
            std::env::temp_dir().join(format!("qwen4-iq4nl-mmap-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        const ROWS: usize = 512;
        const WIDTH: usize = 128; // 4 IQ4_NL blocks * 18 B = 72 B/row (matches real Qwen4 PLE)
        let name = "per_layer_token_embd.weight";
        let gguf_path = dir.join("iq4nl-ple.gguf");
        {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            let string = |buf: &mut Vec<u8>, s: &str| {
                buf.extend((s.len() as u64).to_le_bytes());
                buf.extend(s.bytes());
            };
            string(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            string(&mut b, "qwen4exp");
            string(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend((WIDTH as u64).to_le_bytes());
            b.extend((ROWS as u64).to_le_bytes());
            b.extend((crate::utils::gguf::GgufTensorType::IQ4NL as u32).to_le_bytes());
            b.extend(0u64.to_le_bytes());
            while !b.len().is_multiple_of(32) {
                b.push(0);
            }
            // Cover positive, negative, zero, -0.0, subnormal, and varied f16 scales
            // plus every nibble combination (0..16 x 0..16).
            let special_d: [u16; 8] = [
                half::f16::from_f32(0.015625).to_bits(),
                half::f16::from_f32(-0.0078125).to_bits(),
                0x0000, // +0.0
                0x8000, // -0.0
                0x0001, // smallest f16 subnormal
                half::f16::from_f32(0.12345).to_bits(),
                half::f16::from_f32(-0.3333).to_bits(),
                half::f16::from_f32(1.75).to_bits(),
            ];
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            let mut next_u8 = || -> u8 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as u8
            };
            for row in 0..ROWS {
                for blk in 0..(WIDTH / 32) {
                    let d_bits = if row < 2 {
                        special_d[(row * 4 + blk) % special_d.len()]
                    } else {
                        let s = (((row * 31 + blk * 17) % 199) as f32 - 99.0) * 0.0025;
                        half::f16::from_f32(s).to_bits()
                    };
                    b.extend(d_bits.to_le_bytes());
                    if row == 0 {
                        // Exhaustive low & high nibble coverage across 0..16.
                        for lane in 0..16u8 {
                            let lo = (lane + blk as u8) & 0x0f;
                            let hi = (15 - lane + blk as u8 * 3) & 0x0f;
                            b.push(lo | (hi << 4));
                        }
                    } else {
                        for _ in 0..16 {
                            b.push(next_u8());
                        }
                    }
                }
            }
            std::fs::write(&gguf_path, b).unwrap();
        }

        let mut direct_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let mut ref_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let ple_path = direct_store.descriptor(name).unwrap().path.clone();
        assert!(
            direct_store.mapped_files.contains_key(&ple_path),
            "IQ4_NL PLE GGUF must be mmap-backed on Unix"
        );
        // Strip mmap on the reference store so it takes the KQuantRepacker +
        // GPU `mlx_dequantize("iq4nl")` path.
        ref_store.mapped_files.clear();

        // Prefetch must be a zero-cost no-op (zero Fetcher spawn) for direct mmap IQ4_NL.
        let ar_ids: Vec<usize> = (0..16).map(|i| (i * 29) % ROWS).collect();
        direct_store.prefetch_table_rows(name, &ar_ids).unwrap();
        let prefetch_keys: Vec<(String, usize)> =
            ar_ids.iter().map(|&id| (name.to_string(), id)).collect();
        direct_store.prefetch_rows(&prefetch_keys).unwrap();
        assert!(
            direct_store.rows.is_none(),
            "prefetch must skip Fetcher for direct mmap IQ4_NL"
        );

        // 1. M = 1 AR decode (16 rows, stack buffer fast path): 0-ULP BF16 bit-exact.
        let direct_ar = direct_store.lookup_rows(name, &ar_ids).unwrap();
        let ref_ar = ref_store.lookup_rows(name, &ar_ids).unwrap();
        assert_eq!(direct_ar.dtype().unwrap(), DType::BFloat16);
        assert_eq!(direct_ar.shape().unwrap().as_ref(), &[16, WIDTH as i64]);
        assert!(direct_store.rows.is_none());
        assert!(
            direct_store.cache.is_empty() && direct_store.window_banks.is_empty(),
            "direct mmap IQ4_NL must not churn WindowBank / LRU cache"
        );
        assert_eq!(
            direct_ar.to_uint16_native().unwrap(),
            ref_ar.to_uint16_native().unwrap(),
            "M=1 (16 rows) direct mmap IQ4_NL must match KQuantRepacker + mlx_dequantize bit-for-bit"
        );

        // 2. M = 1024 Prefill (16,384 rows, parallel std::thread::scope path): 0-ULP BF16 bit-exact.
        let prefill_ids: Vec<usize> = (0..16_384).map(|i| (i * 73 + 11) % ROWS).collect();
        let direct_pf = direct_store.lookup_rows(name, &prefill_ids).unwrap();
        let ref_pf = ref_store.lookup_rows(name, &prefill_ids).unwrap();
        assert_eq!(direct_pf.dtype().unwrap(), DType::BFloat16);
        assert_eq!(direct_pf.shape().unwrap().as_ref(), &[16_384, WIDTH as i64]);
        assert!(direct_store.rows.is_none());
        assert!(
            direct_store.cache.is_empty() && direct_store.window_banks.is_empty(),
            "prefill direct mmap IQ4_NL must not churn WindowBank / LRU cache"
        );
        assert_eq!(
            direct_pf.to_uint16_native().unwrap(),
            ref_pf.to_uint16_native().unwrap(),
            "M=1024 (16,384 rows) direct mmap IQ4_NL must match KQuantRepacker + mlx_dequantize bit-for-bit"
        );

        // 3. M > 4096 (70,000 rows > old 65,536 cap): succeeds on BOTH direct mmap IQ4_NL
        //    and auto-chunked generic path, matching bit-for-bit.
        let huge_ids: Vec<usize> = (0..70_000).map(|i| (i * 37 + 3) % ROWS).collect();
        let direct_huge = direct_store.lookup_rows(name, &huge_ids).unwrap();
        let ref_huge = ref_store.lookup_rows(name, &huge_ids).unwrap();
        assert_eq!(
            direct_huge.shape().unwrap().as_ref(),
            &[70_000, WIDTH as i64]
        );
        assert_eq!(
            direct_huge.to_uint16_native().unwrap(),
            ref_huge.to_uint16_native().unwrap(),
            ">65536 rows direct mmap IQ4_NL must match auto-chunked reference bit-for-bit"
        );
    }

    #[cfg(unix)]
    #[test]
    fn direct_mmap_q8_0_matches_gpu_dequant_across_ar_prefill_and_chunked() {
        let dir =
            std::env::temp_dir().join(format!("qwen4-q8-0-mmap-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        const ROWS: usize = 512;
        const WIDTH: usize = 128; // 4 Q8_0 blocks * 34 B = 136 B/row (matches real Qwen4 PLE)
        let name = "per_layer_token_embd.weight";
        let gguf_path = dir.join("q8_0-ple.gguf");
        let mut raw_table = Vec::with_capacity(ROWS * (WIDTH / 32) * 34);
        {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            let string = |buf: &mut Vec<u8>, s: &str| {
                buf.extend((s.len() as u64).to_le_bytes());
                buf.extend(s.bytes());
            };
            string(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            string(&mut b, "qwen4exp");
            string(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend((WIDTH as u64).to_le_bytes());
            b.extend((ROWS as u64).to_le_bytes());
            b.extend((crate::utils::gguf::GgufTensorType::Q8_0 as u32).to_le_bytes());
            b.extend(0u64.to_le_bytes());
            while !b.len().is_multiple_of(32) {
                b.push(0);
            }
            // Cover positive, negative, +0.0, -0.0, smallest f16 subnormal, and varied f16 scales
            // plus exhaustive signed i8 coverage (-128..=127) across rows 0..2.
            let special_d: [u16; 8] = [
                half::f16::from_f32(0.015625).to_bits(),
                half::f16::from_f32(-0.0078125).to_bits(),
                0x0000, // +0.0
                0x8000, // -0.0
                0x0001, // smallest f16 subnormal
                half::f16::from_f32(0.12345).to_bits(),
                half::f16::from_f32(-0.3333).to_bits(),
                half::f16::from_f32(1.75).to_bits(),
            ];
            let mut state = 0xD1B5_4A32_D192_ED03u64;
            let mut next_u8 = || -> u8 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as u8
            };
            for row in 0..ROWS {
                for blk in 0..(WIDTH / 32) {
                    let d_bits = if row < 2 {
                        special_d[(row * 4 + blk) % special_d.len()]
                    } else {
                        let s = (((row * 31 + blk * 17) % 199) as f32 - 99.0) * 0.0025;
                        half::f16::from_f32(s).to_bits()
                    };
                    raw_table.extend(d_bits.to_le_bytes());
                    if row < 2 {
                        let base = (row * WIDTH + blk * 32) as i32 - 128;
                        for lane in 0..32 {
                            raw_table.push((base + lane) as i8 as u8);
                        }
                    } else {
                        for _ in 0..32 {
                            raw_table.push(next_u8());
                        }
                    }
                }
            }
            b.extend(&raw_table);
            std::fs::write(&gguf_path, b).unwrap();
        }

        let ggml_ref_bits = |ids: &[usize]| -> Vec<u16> {
            let row_bytes = (WIDTH / 32) * 34;
            let mut out = Vec::with_capacity(ids.len() * WIDTH);
            for &row_id in ids {
                let row = &raw_table[row_id * row_bytes..(row_id + 1) * row_bytes];
                for blk in row.as_chunks::<34>().0 {
                    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for &q in &blk[2..] {
                        out.push(half::bf16::from_f32(d * (q as i8 as f32)).to_bits());
                    }
                }
            }
            out
        };
        let bf16_ulp_diff = |a: u16, b: u16| -> u32 {
            if (a & 0x7fff) == 0 && (b & 0x7fff) == 0 {
                return 0;
            }
            let ordered = |bits: u16| -> i32 {
                let mag = (bits & 0x7fff) as i32;
                if (bits & 0x8000) != 0 { -mag } else { mag }
            };
            ordered(a).abs_diff(ordered(b))
        };

        let mut direct_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let mut ref_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
        let ple_path = direct_store.descriptor(name).unwrap().path.clone();
        assert!(
            direct_store.mapped_files.contains_key(&ple_path),
            "Q8_0 PLE GGUF must be mmap-backed on Unix"
        );
        assert!(
            direct_store.skips_row_prefetch(name),
            "skips_row_prefetch must be true for mmap-backed Q8_0"
        );
        // Strip mmap on the reference store so it takes the affine repack + GPU `mlx_dequantize` path.
        ref_store.mapped_files.clear();
        assert!(!ref_store.skips_row_prefetch(name));

        // Prefetch must be a zero-cost no-op (zero Fetcher spawn) for direct mmap Q8_0.
        let ar_ids: Vec<usize> = (0..16)
            .map(|i| if i < 2 { i } else { (i * 29) % ROWS })
            .collect();
        direct_store.prefetch_table_rows(name, &ar_ids).unwrap();
        let prefetch_keys: Vec<(String, usize)> =
            ar_ids.iter().map(|&id| (name.to_string(), id)).collect();
        direct_store.prefetch_rows(&prefetch_keys).unwrap();
        assert!(
            direct_store.rows.is_none(),
            "prefetch must skip Fetcher for direct mmap Q8_0"
        );

        let check_batch = |label: &str,
                           ids: &[usize],
                           direct_store: &mut Store,
                           ref_store: &mut Store| {
            let direct = direct_store.lookup_rows(name, ids).unwrap();
            let gpu_ref = ref_store.lookup_rows(name, ids).unwrap();
            assert_eq!(direct.dtype().unwrap(), DType::BFloat16, "{label}");
            assert_eq!(
                direct.shape().unwrap().as_ref(),
                &[ids.len() as i64, WIDTH as i64],
                "{label}"
            );
            assert!(direct_store.rows.is_none(), "{label}: no Fetcher spawn");
            assert!(
                direct_store.cache.is_empty() && direct_store.window_banks.is_empty(),
                "{label}: direct mmap Q8_0 must not churn WindowBank / LRU cache"
            );
            let got = direct.to_uint16_native().unwrap();
            let exact = ggml_ref_bits(ids);
            assert_eq!(
                got.as_slice(),
                exact.as_slice(),
                "{label}: direct mmap Q8_0 must match exact GGML FP32->BF16 ref bit-for-bit (0 ULP)"
            );
            let gpu = gpu_ref.to_uint16_native().unwrap();
            assert_eq!(got.len(), gpu.len(), "{label}");
            let max_ulp = got
                .iter()
                .zip(gpu.iter())
                .map(|(&a, &b)| bf16_ulp_diff(a, b))
                .max()
                .unwrap_or(0);
            assert!(
                max_ulp <= 1,
                "{label}: direct mmap Q8_0 drifted {max_ulp} BF16 ULPs from GPU mlx_dequantize (expected <= 1)"
            );
        };

        // 1. M = 1 AR decode (16 rows, stack buffer fast path <= 2048 elems).
        check_batch(
            "M=1 stack fast path",
            &ar_ids,
            &mut direct_store,
            &mut ref_store,
        );

        // 2. M = 1024 Prefill (16,384 rows, parallel std::thread::scope path > 256 rows).
        let prefill_ids: Vec<usize> = (0..16_384).map(|i| (i * 73 + 11) % ROWS).collect();
        check_batch(
            "M=1024 parallel prefill",
            &prefill_ids,
            &mut direct_store,
            &mut ref_store,
        );

        // 3. M > 4096 (70,000 rows > 65,536 generic chunk cap): direct mmap Q8_0 vs auto-chunked GPU ref.
        let huge_ids: Vec<usize> = (0..70_000).map(|i| (i * 37 + 3) % ROWS).collect();
        check_batch(
            ">65536 chunked prefill",
            &huge_ids,
            &mut direct_store,
            &mut ref_store,
        );
    }

    #[cfg(unix)]
    #[test]
    fn decode_q8_0_and_iq4nl_neon_and_fast_rne_match_half_oracle_bit_exact() {
        // 1. Exhaustive 65,536 f16 scales × all 16 IQ4_NL codes + 32 representative Q8_0 codes.
        let rep_q8: [i8; 32] = [
            -128, -127, -104, -83, -65, -49, -35, -22, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 13,
            25, 38, 53, 64, 69, 89, 100, 113, 120, 125, 126, 127,
        ];
        let mut q8_blk = [0u8; 34];
        for (i, &q) in rep_q8.iter().enumerate() {
            q8_blk[2 + i] = q as u8;
        }
        let mut iq4_blk = [0u8; 18];
        for lane in 0..16 {
            // Low nibble = lane, high nibble = 15 - lane: exercises every code in both halves.
            iq4_blk[2 + lane] = (lane as u8) | (((15 - lane) as u8) << 4);
        }

        let mut scalar_out = [0u16; 32];
        let mut fast_out = [0u16; 32];
        for raw_f16 in 0u16..=u16::MAX {
            let le = raw_f16.to_le_bytes();
            let d = half::f16::from_le_bytes(le).to_f32();

            q8_blk[0..2].copy_from_slice(&le);
            decode_q8_0_row_bf16_scalar(&q8_blk, &mut scalar_out);
            decode_q8_0_row_bf16(&q8_blk, &mut fast_out);
            for (idx, &q) in rep_q8.iter().enumerate() {
                let oracle = half::bf16::from_f32(d * (q as f32)).to_bits();
                assert_eq!(
                    scalar_out[idx], oracle,
                    "Q8_0 scalar mismatch at f16=0x{raw_f16:04x} q={q}"
                );
                assert_eq!(
                    fast_out[idx], oracle,
                    "Q8_0 fast/NEON mismatch at f16=0x{raw_f16:04x} q={q}"
                );
            }

            iq4_blk[0..2].copy_from_slice(&le);
            decode_iq4nl_row_bf16_scalar(&iq4_blk, &mut scalar_out);
            decode_iq4nl_row_bf16(&iq4_blk, &mut fast_out);
            for lane in 0..16 {
                let oracle_lo = half::bf16::from_f32(d * (KVALUES_IQ4NL[lane] as f32)).to_bits();
                let oracle_hi =
                    half::bf16::from_f32(d * (KVALUES_IQ4NL[15 - lane] as f32)).to_bits();
                assert_eq!(
                    scalar_out[lane], oracle_lo,
                    "IQ4_NL scalar lo mismatch at f16=0x{raw_f16:04x} lane={lane}"
                );
                assert_eq!(
                    fast_out[lane], oracle_lo,
                    "IQ4_NL fast/NEON lo mismatch at f16=0x{raw_f16:04x} lane={lane}"
                );
                assert_eq!(
                    scalar_out[lane + 16],
                    oracle_hi,
                    "IQ4_NL scalar hi mismatch at f16=0x{raw_f16:04x} lane={lane}"
                );
                assert_eq!(
                    fast_out[lane + 16],
                    oracle_hi,
                    "IQ4_NL fast/NEON hi mismatch at f16=0x{raw_f16:04x} lane={lane}"
                );
            }
        }

        // 2. All 256 signed `i8` codes against every special `f16` class (+0, -0,
        //    subnormals, normals, tie cases, max finite, +/-Inf, qNaN, sNaN).
        let special_f16: [u16; 16] = [
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest +subnormal
            0x8001, // smallest -subnormal
            0x03FF, // largest +subnormal
            0x0400, // smallest +normal
            0x3C00, // +1.0
            0xBC00, // -1.0
            0x3C01, // 1.0 + 1 ULP (RNE ties)
            0x7BFF, // +max finite (65504.0)
            0xFBFF, // -max finite (-65504.0)
            0x7C00, // +Inf
            0xFC00, // -Inf
            0x7E00, // qNaN
            0x7C01, // sNaN
            0xFFFF, // -NaN payload
        ];
        let mut all_q8 = vec![0u8; 8 * 34];
        let mut all_scalar = vec![0u16; 256];
        let mut all_fast = vec![0u16; 256];
        for raw_f16 in special_f16 {
            let le = raw_f16.to_le_bytes();
            let d = half::f16::from_le_bytes(le).to_f32();
            for b in 0..8 {
                let off = b * 34;
                all_q8[off..off + 2].copy_from_slice(&le);
                for lane in 0..32 {
                    all_q8[off + 2 + lane] = ((b * 32 + lane) as i8) as u8;
                }
            }
            decode_q8_0_row_bf16_scalar(&all_q8, &mut all_scalar);
            decode_q8_0_row_bf16(&all_q8, &mut all_fast);
            for idx in 0..256 {
                let q = idx as u8 as i8;
                let oracle = half::bf16::from_f32(d * (q as f32)).to_bits();
                assert_eq!(
                    all_scalar[idx], oracle,
                    "Q8_0 special f16=0x{raw_f16:04x} q={q} scalar mismatch"
                );
                assert_eq!(
                    all_fast[idx], oracle,
                    "Q8_0 special f16=0x{raw_f16:04x} q={q} fast/NEON mismatch"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn store_async_ple_lookup_parity_and_stats_for_q8_0_and_iq4_nl() {
        use crate::utils::gguf::GgufTensorType;
        let dir =
            std::env::temp_dir().join(format!("mlx-qwen4-async-ple-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        const ROWS: usize = 64;
        const WIDTH: usize = 128;
        let name = "per_layer_token_embd.weight";

        for (tag, gguf_ty, blk_bytes) in [
            ("q8_0", GgufTensorType::Q8_0, 34usize),
            ("iq4_nl", GgufTensorType::IQ4NL, 18usize),
        ] {
            let gguf_path = dir.join(format!("ple_{tag}.gguf"));
            let row_bytes = (WIDTH / 32) * blk_bytes;
            let mut b = Vec::new();
            let push_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend((s.len() as u64).to_le_bytes());
                buf.extend(s.as_bytes());
            };
            b.extend(b"GGUF");
            b.extend(3u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            push_str(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            push_str(&mut b, "qwen4exp");
            push_str(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend((WIDTH as u64).to_le_bytes());
            b.extend((ROWS as u64).to_le_bytes());
            b.extend((gguf_ty as u32).to_le_bytes());
            b.extend(0u64.to_le_bytes());
            let pad = (32 - (b.len() % 32)) % 32;
            b.resize(b.len() + pad, 0);
            let mut raw = vec![0u8; ROWS * row_bytes];
            for r in 0..ROWS {
                for blk in 0..(WIDTH / 32) {
                    let off = r * row_bytes + blk * blk_bytes;
                    let d = half::f16::from_f32(((r * 5 + blk * 3) % 19) as f32 * 0.04 - 0.3);
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for j in 2..blk_bytes {
                        raw[off + j] = ((r * 23 + blk * 17 + j * 7 + 1) & 0xFF) as u8;
                    }
                }
            }
            b.extend(&raw);
            std::fs::write(&gguf_path, &b).unwrap();

            let mut store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
            assert!(
                store.can_direct_inline(name),
                "{tag}: must be direct inline"
            );
            let ple_path = store.descriptor(name).unwrap().path.clone();
            assert!(
                store.ple_files.contains_key(&ple_path),
                "{tag}: dedicated ple_file must be opened in map_ple_files"
            );

            let ids = vec![15usize, 2, 63, 2, 0, 15, 31, 44, 7, 7, 12, 19];
            // Non-blocking prefetch into AnchorCache + advise_mmap_rows.
            store.advise_mmap_rows(name, &[15, 2, 0, 7]);

            let lookups_before = store.lookup.lookups();
            let misses_before = store.lookup.misses();
            let bytes_before = store.bytes_read;

            let pending = store
                .begin_async_ple_lookup(name, &ids)
                .unwrap()
                .expect("async PLE lookup must arm for direct inline table");
            let async_arr = store.finish_async_ple_lookup(pending).unwrap();

            assert_eq!(
                store.lookup.lookups() - lookups_before,
                ids.len() as u64,
                "{tag}: decodedRowLookups parity"
            );
            assert_eq!(
                store.lookup.misses(),
                misses_before,
                "{tag}: decodedRowMisses must remain untouched"
            );
            assert_eq!(
                store.bytes_read - bytes_before,
                (ids.len() * row_bytes) as u64,
                "{tag}: bytes_read parity"
            );
            assert!(
                store.cache.is_empty() && store.window_banks.is_empty() && store.rows.is_none(),
                "{tag}: async PLE lookup must not touch cache/window_banks/Fetcher"
            );

            let sync_arr = store.lookup_rows(name, &ids).unwrap();
            assert_eq!(
                async_arr.to_uint16_native().unwrap(),
                sync_arr.to_uint16_native().unwrap(),
                "{tag}: async PLE lookup must match sync lookup_rows bit-for-bit"
            );

            // Small batch (<= 4 rows) inline pread path parity.
            let small_ids = vec![0usize, 63, 2];
            let small_sync = store.lookup_rows(name, &small_ids).unwrap();
            let small_async = store
                .begin_async_ple_lookup(name, &small_ids)
                .unwrap()
                .unwrap();
            let small_async = store.finish_async_ple_lookup(small_async).unwrap();
            assert_eq!(
                small_sync.to_uint16_native().unwrap(),
                small_async.to_uint16_native().unwrap(),
                "{tag}: <=4 inline pread must match async pool bit-for-bit"
            );

            // Out-of-bounds ID returns Err without leaking stats.
            let err_lookups = store.lookup.lookups();
            assert!(store.begin_async_ple_lookup(name, &[ROWS]).is_err());
            assert_eq!(store.lookup.lookups(), err_lookups);

            // Worker-pool spawn failure must fall back to 0-worker calling-thread
            // decode for >4-row lookups without failing ordinary requests.
            let mut fallback_store = Store::open_fixture(&gguf_path, Some(&dir)).unwrap();
            fallback_store.row_readers = true;
            let _fail_spawn = super::super::ple_pool::FailPlePoolSpawnGuard::arm();
            let fallback_sync = fallback_store.lookup_rows(name, &ids).unwrap();
            assert_eq!(
                fallback_sync.to_uint16_native().unwrap(),
                sync_arr.to_uint16_native().unwrap(),
                "{tag}: worker spawn failure must fall back to calling-thread decode bit-for-bit"
            );
            let fallback_async = fallback_store
                .begin_async_ple_lookup(name, &ids)
                .unwrap()
                .expect("spawn-failure fallback must still produce an async handle");
            let fallback_async = fallback_store
                .finish_async_ple_lookup(fallback_async)
                .unwrap();
            assert_eq!(
                fallback_async.to_uint16_native().unwrap(),
                sync_arr.to_uint16_native().unwrap(),
                "{tag}: async lookup on 0-worker fallback must match bit-for-bit"
            );
        }
    }

    #[test]
    fn sharded_host_fp8_ple_gather_matches_lookup_rows_concat_bit_for_bit() {
        let dir =
            std::env::temp_dir().join(format!("qwen4-sharded-fp8-ple-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        // Write 4 FP8 PLE shards (width=16, 8 rows each) with a shared F32 weight_scale.
        let scale: f32 = 0.03125;
        let mut header_map = serde_json::Map::new();
        let mut payload: Vec<u8> = Vec::new();
        let mut shard_names = Vec::new();
        for s in 0..4usize {
            let raw_name = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
            );
            let canonical = format!("layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
            shard_names.push(canonical);
            let start = payload.len();
            for row in 0..8usize {
                for col in 0..16usize {
                    let b = ((s * 53 + row * 19 + col * 7) & 0xFF) as u8;
                    payload.push(b);
                }
            }
            let end = payload.len();
            header_map.insert(
                raw_name,
                serde_json::json!({
                    "dtype": "F8_E4M3",
                    "shape": [8, 16],
                    "data_offsets": [start, end],
                }),
            );
        }
        {
            let start = payload.len();
            payload.extend_from_slice(&scale.to_le_bytes());
            let end = payload.len();
            header_map.insert(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
                    .to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": [1],
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header_map).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();

        // Build a scattered request with duplicates across all 4 shards (20 total rows).
        let requests: Vec<(usize, usize)> = vec![
            (3, 7),
            (0, 2),
            (2, 5),
            (1, 0),
            (3, 7),
            (0, 6),
            (1, 4),
            (2, 1),
            (0, 2),
            (3, 3),
            (2, 0),
            (1, 7),
            (0, 1),
            (3, 0),
            (1, 4),
            (2, 6),
            (0, 0),
            (1, 2),
            (2, 3),
            (3, 4),
        ];
        let mut by_shard: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 4];
        for (out_pos, &(s, r)) in requests.iter().enumerate() {
            by_shard[s].push((out_pos, r));
        }
        let shard_reqs: Vec<(&str, &[(usize, usize)])> = shard_names
            .iter()
            .zip(by_shard.iter())
            .map(|(n, pairs)| (n.as_str(), pairs.as_slice()))
            .collect();

        // Reference via per-shard `lookup_rows` + `concatenate_many` + `take`.
        let mut ref_store = Store::open_fixture(&dir, Some(&dir)).unwrap();
        let mut banks = Vec::new();
        let mut inv = vec![0i32; requests.len()];
        let mut off = 0i32;
        for (s, pairs) in by_shard.iter().enumerate() {
            let rows: Vec<usize> = pairs.iter().map(|&(_, r)| r).collect();
            banks.push(ref_store.lookup_rows(&shard_names[s], &rows).unwrap());
            for (local, &(pos, _)) in pairs.iter().enumerate() {
                inv[pos] = off + local as i32;
            }
            off += rows.len() as i32;
        }
        let expected = MxArray::concatenate_many(banks.iter().collect(), Some(0))
            .unwrap()
            .take(&MxArray::from_int32(&inv, &[inv.len() as i64]).unwrap(), 0)
            .unwrap();
        let expected_bits = expected.to_uint16_native().unwrap();

        // 1. Default path (mmap on Unix, pread + cuda_raw_rows on Windows).
        let mut fast_store = Store::open_fixture(&dir, Some(&dir)).unwrap();
        let got = fast_store
            .lookup_sharded_rows_host(&shard_reqs, requests.len())
            .unwrap()
            .expect("sharded FP8 PLE must hit host gather");
        assert_eq!(got.dtype().unwrap(), DType::BFloat16);
        assert_eq!(got.shape().unwrap().as_ref(), &[requests.len() as i64, 16]);
        assert_eq!(got.to_uint16_native().unwrap(), expected_bits);

        // 2. Non-mmap path (pread cold + cuda_raw_rows warm hit) must also be 0-ULP exact.
        #[cfg(unix)]
        fast_store.mapped_files.clear();
        let got_cold = fast_store
            .lookup_sharded_rows_host(&shard_reqs, requests.len())
            .unwrap()
            .expect("non-mmap cold sharded FP8 PLE must succeed");
        assert_eq!(got_cold.to_uint16_native().unwrap(), expected_bits);
        let got_warm = fast_store
            .lookup_sharded_rows_host(&shard_reqs, requests.len())
            .unwrap()
            .expect("non-mmap warm sharded FP8 PLE must succeed");
        assert_eq!(got_warm.to_uint16_native().unwrap(), expected_bits);
    }
}
