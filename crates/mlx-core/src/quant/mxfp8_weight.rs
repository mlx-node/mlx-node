//! MXFP8 weight encoding with a ceiling E8M0 exponent.
//!
//! Through pin 053e43fec MLX picked a block's E8M0 scale exponent by rounding
//! `log2(amax / 448)` to nearest (`backend/metal/kernels/fp8.h`). Rounding
//! lands within a factor of sqrt(2) either side, so exactly half of all blocks
//! get an exponent below their own maximum — and any exponent below it leaves
//! that maximum past E4M3's top code, where the cast saturates it, by as much
//! as 1.41x.
//!
//! Taking the ceiling instead cannot saturate: `2^ceil(log2(amax / 448)) * 448`
//! is at or above `amax` by construction. It costs at most one binade of
//! headroom, and E4M3 spans 2^-9 to 448 — about 2^17.8 of dynamic range — so a
//! block of 32 never comes close to the bottom of that. Measured on real
//! Qwen3.5 and Qwen3.8 attention, GDN and FFN weights, the relative error falls
//! from 6.6-8.1% to a flat 2.66%, which is the E4M3 element grid's own floor.
//!
//! This is where MXFP8 parts company with MXFP4, which searches two candidates
//! per block instead. E2M1 has eight values and spans 0.5 to 6, so one binade
//! of headroom is a quarter of the format and the clip-versus-resolution trade
//! is genuinely balanced. At eight bits it is not: once the ceiling removes the
//! saturation there is nothing left for a search to find, and
//! `mxfp8_ceil_is_not_beaten_by_the_two_candidate_search` measures that.
//!
//! The ceiling is also the rule everyone else uses for E8M0 — NVIDIA modelopt,
//! vLLM, and CUTLASS, whose `float_ue8m0_t` conversion is Blackwell's
//! `cvt.rp` (round toward +infinity) in silicon. Upstream MLX 02adf7b21 moved
//! Metal, the CPU helper and the portable fallback to the same rule, so this
//! encoder's scale bytes are now `mlx_quantize`'s. The one difference left is
//! a byte-0 block, where MLX writes `w * 0` and so a negative-zero code for a
//! negative element; this encoder writes the positive zero code. Both decode
//! to zero. `quantize_mxfp8_mlx_round_up` keeps MLX's bytes wired up and
//! `mxfp8_round_up_reference_is_bit_identical_to_mlx_quantize` pins them.
//!
//! There is no way to turn the ceiling off in production. A `#[cfg(test)]`
//! `quantize_mxfp8_mlx_rounded` keeps the old round-to-nearest rule wired up
//! as the baseline the ceiling was measured against.

use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};
use crate::quant::mx_common::{
    E8M0_EXPONENT_MAX, E8M0_EXPONENT_MIN, MX_GROUP_SIZE, e8m0_ceil_exponent, e8m0_decode,
    e8m0_degenerate_byte, scaled,
};
/// Only [`block_scale_byte_mlx_rounded`] and the `quantize_mxfp8_*` reference
/// hooks still need `e8m0_exponent` and `quantize_mx`.
#[cfg(any(test, feature = "test-hooks"))]
use crate::quant::mx_common::{e8m0_exponent, quantize_mx};

/// Serialized per-layer mode discriminator.
pub const MXFP8_MODE: &str = "mxfp8";
/// MX formats scale one block of 32 values.
pub const MXFP8_GROUP_SIZE: i64 = MX_GROUP_SIZE;
/// Four E4M3 bytes per packed `Uint32` word.
const VALUES_PER_WORD: i64 = 4;
/// E4M3's largest finite magnitude; the block scale targets it.
const E4M3_MAX: f32 = 448.0;

/// Serialized per-layer mode discriminator for NVFP4 (FP4 E2M1 + FP8 E4M3FN scales).
pub const NVFP4_MODE: &str = "nvfp4";
/// NVFP4 scales one block of 16 values by an unsigned E4M3FN scale byte.
pub const NVFP4_GROUP_SIZE: i64 = 16;
/// Eight E2M1 nibbles per packed `Uint32` word (little-endian).
const NVFP4_VALUES_PER_WORD: i64 = 8;
/// E2M1's largest finite magnitude; the NVFP4 block scale targets it.
const E2M1_MAX: f32 = 6.0;
/// Host source-byte budget per axis-0 chunk when streaming large 3-D expert stacks.
const CHUNK_SOURCE_BYTE_BUDGET: usize = 128 << 20;

/// f32 bit pattern of 448.0, the value `fp8.h` saturates at.
const E4M3_MAX_BITS: u32 = 543 << 21;
/// 2^14, whose f32 ulp is 2^-9 — E4M3's subnormal step. Adding it makes the
/// f32 adder round onto that grid.
const SUBNORMAL_OFFSET_BITS: u32 = 141 << 23;
/// 2^-6, E4M3's smallest normal magnitude.
const E4M3_MIN_NORMAL_BITS: u32 = 121 << 23;
/// `fp8.h`'s `((uint32_t)(7 - 127) << 23) + 0x7FFFF`: rebias f32's exponent
/// from 127 to E4M3's 7 and add one below half an ulp of the shift below, so
/// that adding `mantissa_odd` completes round-half-to-even.
const NORMAL_REBIAS: u32 = (((7i32 - 127) as u32) << 23).wrapping_add(0x7_FFFF);

/// Round `x` to E4M3, returning the byte with the sign in bit 7.
///
/// A bit-exact port of `fp8.h`'s `fp8_e4m3` constructor, itself PyTorch's
/// `Float8_e4m3fn` cast: round half to even, saturate to +-448 rather than
/// overflow to NaN. MLX's CPU helper (`backend/cpu/unary_ops.h`) is the same
/// arithmetic, so unlike E2M1 there is no Metal-versus-CPU disagreement to
/// choose between.
#[inline]
fn e4m3_code(x: f32) -> u8 {
    let raw = x.to_bits();
    let sign = raw & 0x8000_0000;
    let f_bits = raw ^ sign;
    let magnitude: u8 = if f_bits >= E4M3_MAX_BITS {
        // Saturating: 448 and above, infinity and NaN alike.
        0x7E
    } else if f_bits < E4M3_MIN_NORMAL_BITS {
        let offset = (f32::from_bits(f_bits) + f32::from_bits(SUBNORMAL_OFFSET_BITS)).to_bits();
        offset.wrapping_sub(SUBNORMAL_OFFSET_BITS) as u8
    } else {
        // The increment lands before the shift on purpose: it only carries when
        // the discarded bits are exactly a half ulp, which is the tie.
        let mantissa_odd = (f_bits >> 20) & 1;
        let rounded = f_bits
            .wrapping_add(NORMAL_REBIAS)
            .wrapping_add(mantissa_odd);
        (rounded >> 20) as u8
    };
    magnitude | (sign >> 24) as u8
}

/// Compile-time magnitude an E4M3 code dequantizes to.
///
/// Mirrors `fp8.h`'s `operator float()`, which routes through half: every
/// finite E4M3 value is a half value divided by 256, so that route is exact and
/// this arithmetic reproduces it.
const fn e4m3_magnitude_const(code: u8) -> f32 {
    let exponent = ((code >> 3) & 0xF) as i32;
    let mantissa = (code & 0x7) as f32;
    if exponent == 0 {
        // Subnormal: m * 2^-9.
        mantissa * (1.0 / 512.0)
    } else {
        // Normal: (8 + m) * 2^(e - 10).
        (8.0 + mantissa) * f32::from_bits(((exponent - 10 + 127) as u32) << 23)
    }
}

/// Precomputed `1.0f32 / e4m3_magnitude(code)` for every unsigned E4M3 scale
/// byte `0x00..=0x7E`, with `0x00 -> 0.0` (matching Metal `fp_quantized.h`'s
/// `(scale_enc_b == 0) ? 0.0f : (1.0f / scale_enc_b)` under `-fno-fast-math`).
///
/// Multiplying by `inv_scale` rather than dividing by `scale` is required for
/// bit-exact parity with MLX's Metal/CUDA NVFP4 kernels on non-power-of-two
/// E4M3 scales (e.g. `1.875 * (1.0f / 1.5f)` vs `1.875 / 1.5f`), and also
/// preserves the sign of `-0.0` when `scale == 0`.
const E4M3_INV_SCALE_LUT: [f32; 128] = {
    let mut lut = [0.0f32; 128];
    let mut code = 1u8;
    while code < 127 {
        lut[code as usize] = 1.0f32 / e4m3_magnitude_const(code);
        code += 1;
    }
    lut
};

/// Round `x` to E2M1 (FP4: 1 sign, 2 exponent, 1 mantissa), returning the low
/// 4 bits (`0x0..=0xF`).
///
/// Bit-exact port of MLX's Metal `fp4.h` `fp4_e2m1(float)` constructor
/// (round-half-to-even, saturate to `+-6.0`, `NaN -> 0x7`).
#[inline]
fn e2m1_code(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7;
    }
    let sign_bit = ((x.to_bits() >> 28) & 0x8) as u8;
    let abs = x.abs();
    let mag = if abs > 5.0 {
        0x7
    } else if abs >= 3.5 {
        0x6
    } else if abs > 2.5 {
        0x5
    } else if abs >= 1.75 {
        0x4
    } else if abs > 1.25 {
        0x3
    } else if abs >= 0.75 {
        0x2
    } else if abs > 0.25 {
        0x1
    } else {
        0x0
    };
    mag | sign_bit
}

/// Magnitude an E4M3 code dequantizes to.
///
/// Only the two-candidate comparison below needs this: the shipping encoder
/// picks its exponent without ever measuring a residual.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[inline]
pub fn e4m3_magnitude(code: u8) -> f32 {
    e4m3_magnitude_const(code)
}

/// The `amax / 448` an E8M0 exponent has to cover, or the degenerate byte the
/// kernel emits when no exponent can.
///
/// Shared by the shipping ceiling and the `#[cfg(test)]` reference so the two
/// can differ ONLY in the rounding rule — the f32 division the kernel performs
/// before the cast, the clamp and the degenerate bytes are the kernel's, in
/// both.
#[inline]
fn block_scale_target(block: &[f32]) -> core::result::Result<f32, u8> {
    let amax = block.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let target = amax / E4M3_MAX;
    if !target.is_finite() || target <= 0.0 {
        return Err(e8m0_degenerate_byte(target));
    }
    Ok(target)
}

/// The E8M0 scale byte for one block: the ceiling, which cannot leave the
/// block's maximum past E4M3's top code.
#[inline]
fn block_scale_byte(block: &[f32]) -> u8 {
    match block_scale_target(block) {
        Err(byte) => byte,
        Ok(target) => {
            (e8m0_ceil_exponent(target).clamp(E8M0_EXPONENT_MIN, E8M0_EXPONENT_MAX) + 127) as u8
        }
    }
}

/// MLX's choice through pin 053e43fec: `log2(amax / 448)` rounded to nearest.
/// Not what ships — see the module docs. Also the second candidate
/// [`quantize_mxfp8_best_of_two`] measures.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[inline]
pub fn block_scale_byte_mlx_rounded(block: &[f32]) -> u8 {
    match block_scale_target(block) {
        Err(byte) => byte,
        Ok(target) => {
            (e8m0_exponent(target).clamp(E8M0_EXPONENT_MIN, E8M0_EXPONENT_MAX) + 127) as u8
        }
    }
}

/// Pack one block's elements at `scale` into `packed`.
#[cfg(any(test, feature = "test-hooks"))]
#[inline]
fn pack_block(block: &[f32], scale: f32, packed: &mut Vec<u32>) {
    for word in block.as_chunks::<{ VALUES_PER_WORD as usize }>().0 {
        let mut packed_word = 0u32;
        for (lane, value) in word.iter().enumerate() {
            packed_word |= (e4m3_code(scaled(*value, scale)) as u32) << (8 * lane);
        }
        packed.push(packed_word);
    }
}

/// Encode `values` — a whole number of blocks — into `packed` and `scales`,
/// taking each block's E8M0 byte from `block_byte`.
///
/// The rule is a parameter so the shipping encoder, the reference and the
/// two-candidate measurement all run the SAME row loop.
#[cfg(any(test, feature = "test-hooks"))]
#[inline]
fn encode_rows_with(
    values: &[f32],
    packed: &mut Vec<u32>,
    scales: &mut Vec<u8>,
    block_byte: impl Fn(&[f32]) -> u8,
) {
    for block in values.as_chunks::<{ MXFP8_GROUP_SIZE as usize }>().0 {
        let byte = block_byte(block);
        scales.push(byte);
        pack_block(block, e8m0_decode(byte), packed);
    }
}

#[inline]
fn encode_mxfp8_block(f32_block: &[f32; 32], dst_words: &mut [u32; 8], dst_scale: &mut u8) {
    let byte = block_scale_byte(f32_block);
    *dst_scale = byte;
    let scale = e8m0_decode(byte);
    for (dst_w, f32_word) in dst_words
        .iter_mut()
        .zip(f32_block.as_chunks::<{ VALUES_PER_WORD as usize }>().0)
    {
        let mut packed_word = 0u32;
        for (lane, &value) in f32_word.iter().enumerate() {
            packed_word |= (e4m3_code(scaled(value, scale)) as u32) << (8 * lane);
        }
        *dst_w = packed_word;
    }
}

#[inline]
fn encode_nvfp4_block(f32_block: &[f32; 16], dst_words: &mut [u32; 2], dst_scale: &mut u8) {
    let amax = f32_block.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let scale_byte = e4m3_code(amax / E2M1_MAX);
    *dst_scale = scale_byte;
    // `amax >= 0.0` and never NaN, so `scale_byte` is always in `0x00..=0x7E`.
    let inv_scale = E4M3_INV_SCALE_LUT[(scale_byte & 0x7F) as usize];
    let mut w0 = 0u32;
    for (lane, &value) in f32_block[..8].iter().enumerate() {
        w0 |= (e2m1_code(value * inv_scale) as u32) << (4 * lane);
    }
    let mut w1 = 0u32;
    for (lane, &value) in f32_block[8..].iter().enumerate() {
        w1 |= (e2m1_code(value * inv_scale) as u32) << (4 * lane);
    }
    dst_words[0] = w0;
    dst_words[1] = w1;
}

trait BlockCodec: Sync {
    const GROUP_SIZE: usize;
    const VALUES_PER_WORD: usize;
    const WORDS_PER_BLOCK: usize = Self::GROUP_SIZE / Self::VALUES_PER_WORD;

    fn encode_bf16_bytes_chunk(src: &[u8], packed_out: &mut [u32], scales_out: &mut [u8]);
    fn encode_bf16_u16_chunk(src: &[u16], packed_out: &mut [u32], scales_out: &mut [u8]);
    fn encode_f16_u16_chunk(src: &[u16], packed_out: &mut [u32], scales_out: &mut [u8]);
    fn encode_f32_chunk(src: &[f32], packed_out: &mut [u32], scales_out: &mut [u8]);
}

struct Mxfp8Codec;

impl BlockCodec for Mxfp8Codec {
    const GROUP_SIZE: usize = MXFP8_GROUP_SIZE as usize;
    const VALUES_PER_WORD: usize = VALUES_PER_WORD as usize;

    #[inline]
    fn encode_bf16_bytes_chunk(src: &[u8], packed_out: &mut [u32], scales_out: &mut [u8]) {
        let raw_blocks = src.as_chunks::<64>().0;
        let packed_blocks = packed_out.as_chunks_mut::<8>().0;
        for (raw_block, (dst_words, dst_scale)) in raw_blocks
            .iter()
            .zip(packed_blocks.iter_mut().zip(scales_out.iter_mut()))
        {
            let mut f32_block = [0.0f32; 32];
            for (dst, pair) in f32_block.iter_mut().zip(raw_block.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(*pair);
                *dst = f32::from_bits((bits as u32) << 16);
            }
            encode_mxfp8_block(&f32_block, dst_words, dst_scale);
        }
    }

    #[inline]
    fn encode_bf16_u16_chunk(src: &[u16], packed_out: &mut [u32], scales_out: &mut [u8]) {
        let raw_blocks = src.as_chunks::<32>().0;
        let packed_blocks = packed_out.as_chunks_mut::<8>().0;
        for (raw_block, (dst_words, dst_scale)) in raw_blocks
            .iter()
            .zip(packed_blocks.iter_mut().zip(scales_out.iter_mut()))
        {
            let mut f32_block = [0.0f32; 32];
            for (dst, &bits) in f32_block.iter_mut().zip(raw_block.iter()) {
                *dst = f32::from_bits((bits as u32) << 16);
            }
            encode_mxfp8_block(&f32_block, dst_words, dst_scale);
        }
    }

    #[inline]
    fn encode_f16_u16_chunk(src: &[u16], packed_out: &mut [u32], scales_out: &mut [u8]) {
        let raw_blocks = src.as_chunks::<32>().0;
        let packed_blocks = packed_out.as_chunks_mut::<8>().0;
        for (raw_block, (dst_words, dst_scale)) in raw_blocks
            .iter()
            .zip(packed_blocks.iter_mut().zip(scales_out.iter_mut()))
        {
            let mut f32_block = [0.0f32; 32];
            for (dst, &bits) in f32_block.iter_mut().zip(raw_block.iter()) {
                *dst = half::f16::from_bits(bits).to_f32();
            }
            encode_mxfp8_block(&f32_block, dst_words, dst_scale);
        }
    }

    #[inline]
    fn encode_f32_chunk(src: &[f32], packed_out: &mut [u32], scales_out: &mut [u8]) {
        let raw_blocks = src.as_chunks::<32>().0;
        let packed_blocks = packed_out.as_chunks_mut::<8>().0;
        for (f32_block, (dst_words, dst_scale)) in raw_blocks
            .iter()
            .zip(packed_blocks.iter_mut().zip(scales_out.iter_mut()))
        {
            encode_mxfp8_block(f32_block, dst_words, dst_scale);
        }
    }
}

struct Nvfp4Codec;

impl BlockCodec for Nvfp4Codec {
    const GROUP_SIZE: usize = NVFP4_GROUP_SIZE as usize;
    const VALUES_PER_WORD: usize = NVFP4_VALUES_PER_WORD as usize;

    #[inline]
    fn encode_bf16_bytes_chunk(src: &[u8], packed_out: &mut [u32], scales_out: &mut [u8]) {
        let raw_blocks = src.as_chunks::<32>().0;
        let packed_blocks = packed_out.as_chunks_mut::<2>().0;
        for (raw_block, (dst_words, dst_scale)) in raw_blocks
            .iter()
            .zip(packed_blocks.iter_mut().zip(scales_out.iter_mut()))
        {
            let mut f32_block = [0.0f32; 16];
            for (dst, pair) in f32_block.iter_mut().zip(raw_block.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(*pair);
                *dst = f32::from_bits((bits as u32) << 16);
            }
            encode_nvfp4_block(&f32_block, dst_words, dst_scale);
        }
    }

    #[inline]
    fn encode_bf16_u16_chunk(src: &[u16], packed_out: &mut [u32], scales_out: &mut [u8]) {
        let raw_blocks = src.as_chunks::<16>().0;
        let packed_blocks = packed_out.as_chunks_mut::<2>().0;
        for (raw_block, (dst_words, dst_scale)) in raw_blocks
            .iter()
            .zip(packed_blocks.iter_mut().zip(scales_out.iter_mut()))
        {
            let mut f32_block = [0.0f32; 16];
            for (dst, &bits) in f32_block.iter_mut().zip(raw_block.iter()) {
                *dst = f32::from_bits((bits as u32) << 16);
            }
            encode_nvfp4_block(&f32_block, dst_words, dst_scale);
        }
    }

    #[inline]
    fn encode_f16_u16_chunk(src: &[u16], packed_out: &mut [u32], scales_out: &mut [u8]) {
        let raw_blocks = src.as_chunks::<16>().0;
        let packed_blocks = packed_out.as_chunks_mut::<2>().0;
        for (raw_block, (dst_words, dst_scale)) in raw_blocks
            .iter()
            .zip(packed_blocks.iter_mut().zip(scales_out.iter_mut()))
        {
            let mut f32_block = [0.0f32; 16];
            for (dst, &bits) in f32_block.iter_mut().zip(raw_block.iter()) {
                *dst = half::f16::from_bits(bits).to_f32();
            }
            encode_nvfp4_block(&f32_block, dst_words, dst_scale);
        }
    }

    #[inline]
    fn encode_f32_chunk(src: &[f32], packed_out: &mut [u32], scales_out: &mut [u8]) {
        let raw_blocks = src.as_chunks::<16>().0;
        let packed_blocks = packed_out.as_chunks_mut::<2>().0;
        for (f32_block, (dst_words, dst_scale)) in raw_blocks
            .iter()
            .zip(packed_blocks.iter_mut().zip(scales_out.iter_mut()))
        {
            encode_nvfp4_block(f32_block, dst_words, dst_scale);
        }
    }
}

fn encode_slice_parallel<T: Sync>(
    src: &[T],
    items_per_block: usize,
    words_per_block: usize,
    packed_out: &mut [u32],
    scales_out: &mut [u8],
    encode_chunk: impl Fn(&[T], &mut [u32], &mut [u8]) + Sync,
) {
    let total_blocks = scales_out.len();
    if total_blocks == 0 {
        return;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(total_blocks)
        .max(1);
    if threads == 1 || std::mem::size_of_val(src) < 64 * 1024 {
        encode_chunk(src, packed_out, scales_out);
        return;
    }
    let chunk_blocks = total_blocks.div_ceil(threads);
    std::thread::scope(|scope| {
        for ((in_chunk, out_w), out_s) in src
            .chunks(chunk_blocks * items_per_block)
            .zip(packed_out.chunks_mut(chunk_blocks * words_per_block))
            .zip(scales_out.chunks_mut(chunk_blocks))
        {
            scope.spawn(|| {
                encode_chunk(in_chunk, out_w, out_s);
            });
        }
    });
}

fn encode_bf16_rows_with<C: BlockCodec>(
    bf16_le_bytes: &[u8],
    k: usize,
    fn_name: &str,
) -> Result<(Vec<u32>, Vec<u8>)> {
    let group = C::GROUP_SIZE;
    if k == 0 || !k.is_multiple_of(group) {
        return Err(Error::from_reason(format!(
            "{fn_name}: k={k} must be a positive multiple of {group}"
        )));
    }
    let row_bytes = k
        .checked_mul(2)
        .ok_or_else(|| Error::from_reason(format!("{fn_name}: row byte size overflow")))?;
    if !bf16_le_bytes.len().is_multiple_of(row_bytes) {
        return Err(Error::from_reason(format!(
            "{fn_name}: input length {} is not a multiple of row_bytes={row_bytes}",
            bf16_le_bytes.len()
        )));
    }
    let rows = bf16_le_bytes.len() / row_bytes;
    let words_per_row = k / C::VALUES_PER_WORD;
    let scales_per_row = k / group;
    let total_words = rows
        .checked_mul(words_per_row)
        .ok_or_else(|| Error::from_reason(format!("{fn_name}: packed length overflow")))?;
    let total_scales = rows
        .checked_mul(scales_per_row)
        .ok_or_else(|| Error::from_reason(format!("{fn_name}: scales length overflow")))?;

    let mut packed = vec![0u32; total_words];
    let mut scales = vec![0u8; total_scales];
    if rows == 0 {
        return Ok((packed, scales));
    }

    encode_slice_parallel(
        bf16_le_bytes,
        group * 2,
        C::WORDS_PER_BLOCK,
        &mut packed,
        &mut scales,
        C::encode_bf16_bytes_chunk,
    );
    Ok((packed, scales))
}

fn encode_array_slice_with<C: BlockCodec>(
    source: &MxArray,
    dtype: DType,
    packed_out: &mut [u32],
    scales_out: &mut [u8],
) -> Result<()> {
    match dtype {
        DType::BFloat16 => {
            let raw = source.to_uint16_native()?;
            encode_slice_parallel(
                &raw,
                C::GROUP_SIZE,
                C::WORDS_PER_BLOCK,
                packed_out,
                scales_out,
                C::encode_bf16_u16_chunk,
            );
        }
        DType::Float16 => {
            let raw = source.to_uint16_native()?;
            encode_slice_parallel(
                &raw,
                C::GROUP_SIZE,
                C::WORDS_PER_BLOCK,
                packed_out,
                scales_out,
                C::encode_f16_u16_chunk,
            );
        }
        DType::Float32 => {
            let raw = source.to_float32_vec()?;
            encode_slice_parallel(
                &raw,
                C::GROUP_SIZE,
                C::WORDS_PER_BLOCK,
                packed_out,
                scales_out,
                C::encode_f32_chunk,
            );
        }
        other => {
            return Err(Error::from_reason(format!(
                "unsupported floating dtype {other:?} in block encoder"
            )));
        }
    }
    Ok(())
}

fn quantize_with_codec<C: BlockCodec>(
    weight: &MxArray,
    mode: &str,
    key_for_error: &str,
) -> Result<(MxArray, MxArray)> {
    let dtype = weight.dtype()?;
    let elem_bytes: i64 = match dtype {
        DType::BFloat16 | DType::Float16 => 2,
        DType::Float32 => 4,
        _ => {
            return Err(Error::from_reason(format!(
                "{mode} quantization for '{key_for_error}' requires a floating source weight, got {dtype:?}"
            )));
        }
    };
    let shape = weight.shape()?.to_vec();
    if shape.len() < 2 {
        return Err(Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' needs at least a 2-D weight, got {shape:?}"
        )));
    }
    let last = *shape.last().ok_or_else(|| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' got an empty shape"
        ))
    })?;
    let group_i64 = C::GROUP_SIZE as i64;
    let vpw_i64 = C::VALUES_PER_WORD as i64;
    if last <= 0 || last % group_i64 != 0 {
        return Err(Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' needs a last dimension divisible by \
             {group_i64}, got {shape:?}"
        )));
    }

    let mut packed_shape = shape.clone();
    let mut scales_shape = shape.clone();
    *packed_shape.last_mut().ok_or_else(|| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' got an empty shape"
        ))
    })? = last / vpw_i64;
    *scales_shape.last_mut().ok_or_else(|| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' got an empty shape"
        ))
    })? = last / group_i64;

    let leading = shape[0];
    let per_leading: i64 = shape[1..].iter().product();
    if leading == 0 || per_leading == 0 {
        return Ok((
            MxArray::from_uint32(&[], &packed_shape)?,
            MxArray::from_uint8(&[], &scales_shape)?,
        ));
    }

    let total_elems = usize::try_from(leading.checked_mul(per_leading).ok_or_else(|| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' element count overflow for {shape:?}"
        ))
    })?)
    .map_err(|_| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' negative shape {shape:?}"
        ))
    })?;
    let words_per_leading = usize::try_from(per_leading / vpw_i64).map_err(|_| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' negative shape {shape:?}"
        ))
    })?;
    let scales_per_leading = usize::try_from(per_leading / group_i64).map_err(|_| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' negative shape {shape:?}"
        ))
    })?;

    let mut packed = vec![0u32; total_elems / C::VALUES_PER_WORD];
    let mut scales = vec![0u8; total_elems / C::GROUP_SIZE];

    let bytes_per_leading = per_leading.saturating_mul(elem_bytes).max(1);
    let chunk = ((CHUNK_SOURCE_BYTE_BUDGET as i64 / bytes_per_leading).max(1)).min(leading);

    if chunk >= leading {
        encode_array_slice_with::<C>(weight, dtype, &mut packed, &mut scales)?;
    } else {
        let mut start = 0i64;
        while start < leading {
            let end = (start + chunk).min(leading);
            let start_u = usize::try_from(start).map_err(|_| {
                Error::from_reason(format!(
                    "{mode} quantization for '{key_for_error}' negative chunk offset {start}"
                ))
            })?;
            let end_u = usize::try_from(end).map_err(|_| {
                Error::from_reason(format!(
                    "{mode} quantization for '{key_for_error}' negative chunk offset {end}"
                ))
            })?;
            let source = weight.slice_axis(0, start, end)?;
            encode_array_slice_with::<C>(
                &source,
                dtype,
                &mut packed[start_u * words_per_leading..end_u * words_per_leading],
                &mut scales[start_u * scales_per_leading..end_u * scales_per_leading],
            )?;
            drop(source);
            crate::array::memory::synchronize_and_clear_cache();
            start = end;
        }
    }

    Ok((
        MxArray::from_uint32(&packed, &packed_shape)?,
        MxArray::from_uint8(&scales, &scales_shape)?,
    ))
}

/// Pure-Rust MXFP8 encoder over raw little-endian BF16 row bytes `[rows, k]`.
///
/// Bit-identical to [`quantize_mxfp8`] on a BF16 `[rows, k]` array, without
/// allocating MLX arrays or touching the GPU. Parallelized across block chunks
/// with `std::thread::scope`.
pub fn encode_bf16_rows_mxfp8(bf16_le_bytes: &[u8], k: usize) -> Result<(Vec<u32>, Vec<u8>)> {
    encode_bf16_rows_with::<Mxfp8Codec>(bf16_le_bytes, k, "encode_bf16_rows_mxfp8")
}

/// Pure-Rust NVFP4 encoder over raw little-endian BF16 row bytes `[rows, k]`.
///
/// Bit-identical to MLX's Metal/CUDA `quantize(..., group_size=16, bits=4, mode="nvfp4")`
/// on a BF16 `[rows, k]` array, without allocating MLX arrays or touching the
/// GPU. Parallelized across block chunks with `std::thread::scope`.
pub fn encode_bf16_rows_nvfp4(bf16_le_bytes: &[u8], k: usize) -> Result<(Vec<u32>, Vec<u8>)> {
    encode_bf16_rows_with::<Nvfp4Codec>(bf16_le_bytes, k, "encode_bf16_rows_nvfp4")
}

/// Quantize a 2-D dense or 3-D expert-stack weight to MXFP8 checkpoint storage.
///
/// For source `weight[..., K]`, emits packed `Uint32 [..., K / 4]` with element
/// `j` of a row in byte `j % 4` of word `j / 4`, and `Uint8 [..., K / 32]`
/// E8M0 scale bytes. There is no `.biases` tensor.
///
/// Every block's E8M0 exponent is the ceiling; this is the only MXFP8 encoder
/// convert has. Runs directly on raw BF16/F16/F32 rows in parallel across all
/// CPU cores without allocating intermediate `f32` vectors.
pub fn quantize_mxfp8(weight: &MxArray, key_for_error: &str) -> Result<(MxArray, MxArray)> {
    quantize_with_codec::<Mxfp8Codec>(weight, MXFP8_MODE, key_for_error)
}

/// Quantize a 2-D dense or 3-D expert-stack weight to NVFP4 checkpoint storage.
///
/// For source `weight[..., K]` (`K % 16 == 0`), emits packed `Uint32 [..., K / 8]`
/// with 8 little-endian E2M1 nibbles per word, and `Uint8 [..., K / 16]`
/// unsigned E4M3FN scale bytes. There is no `.biases` tensor.
///
/// Bit-exact with MLX's Metal/CUDA `nvfp4` kernel while running parallel
/// pure-Rust directly on BF16/F16/F32 rows without MLX's slow CPU fallback.
pub fn quantize_nvfp4(weight: &MxArray, key_for_error: &str) -> Result<(MxArray, MxArray)> {
    quantize_with_codec::<Nvfp4Codec>(weight, NVFP4_MODE, key_for_error)
}

/// MLX's MXFP8 encoder through pin 053e43fec — [`quantize_mxfp8`] with the
/// rounding restored. See [`block_scale_byte_mlx_rounded`].
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn quantize_mxfp8_mlx_rounded(
    weight: &MxArray,
    key_for_error: &str,
) -> Result<(MxArray, MxArray)> {
    quantize_mx(
        weight,
        MXFP8_MODE,
        VALUES_PER_WORD,
        key_for_error,
        |values, packed, scales| {
            encode_rows_with(values, packed, scales, block_scale_byte_mlx_rounded);
        },
    )
}

/// MLX's MXFP8 encoder since upstream 02adf7b21, byte for byte: the shipping
/// ceiling, plus the negative-zero codes MLX writes for the negative elements
/// of a byte-0 block.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn quantize_mxfp8_mlx_round_up(
    weight: &MxArray,
    key_for_error: &str,
) -> Result<(MxArray, MxArray)> {
    quantize_mx(
        weight,
        MXFP8_MODE,
        VALUES_PER_WORD,
        key_for_error,
        |values, packed, scales| {
            for block in values.as_chunks::<{ MXFP8_GROUP_SIZE as usize }>().0 {
                let byte = block_scale_byte(block);
                scales.push(byte);
                let start = packed.len();
                pack_block(block, e8m0_decode(byte), packed);
                if byte == 0 {
                    let words = block.as_chunks::<{ VALUES_PER_WORD as usize }>().0;
                    for (word, lanes) in packed[start..].iter_mut().zip(words) {
                        for (lane, value) in lanes.iter().enumerate() {
                            if value.is_sign_negative() {
                                *word |= 0x80 << (8 * lane);
                            }
                        }
                    }
                }
            }
        },
    )
}

/// The MXFP4 two-candidate search, run on MXFP8 blocks.
///
/// Not what the encoder ships — the whole claim of this module is that the
/// ceiling already exhausts what a search over E8M0 can find at eight bits.
/// That claim is worth keeping measured, so the alternative stays wired up for
/// `mxfp8_ceil_is_not_beaten_by_the_two_candidate_search` to run against real
/// weights rather than against memory.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn quantize_mxfp8_best_of_two(
    weight: &MxArray,
    key_for_error: &str,
) -> Result<(MxArray, MxArray)> {
    fn block_error(block: &[f32], scale: f32) -> f64 {
        block
            .iter()
            .map(|value| {
                let code = e4m3_code(scaled(*value, scale));
                let magnitude = e4m3_magnitude(code) * scale;
                let dequantized = if code & 0x80 == 0 {
                    magnitude
                } else {
                    -magnitude
                };
                let residual = (dequantized - value) as f64;
                residual * residual
            })
            .sum()
    }

    quantize_mx(
        weight,
        MXFP8_MODE,
        VALUES_PER_WORD,
        key_for_error,
        |values, packed, scales| {
            encode_rows_with(values, packed, scales, |block| {
                let nearest = block_scale_byte_mlx_rounded(block);
                let ceil = block_scale_byte(block);
                if ceil != nearest
                    && block_error(block, e8m0_decode(ceil))
                        < block_error(block, e8m0_decode(nearest))
                {
                    ceil
                } else {
                    nearest
                }
            });
        },
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    pub const E4M3_MAX_BITS: u32 = super::E4M3_MAX_BITS;
    pub const E4M3_MAX: f32 = super::E4M3_MAX;

    pub fn e4m3_code(x: f32) -> u8 {
        super::e4m3_code(x)
    }

    pub fn block_scale_byte(block: &[f32]) -> u8 {
        super::block_scale_byte(block)
    }
}
