//! Shared plumbing for the two MX weight encoders.
//!
//! MXFP4 and MXFP8 differ only in the element format and how many of them a
//! packed word holds. Both scale a block of 32 by a shared E8M0 exponent that
//! MLX picks the same way in both cases, and both have to stream a weight in
//! row chunks so a 3-D expert stack never lands on the heap whole. That is what
//! lives here; the element codec and the exponent rule stay with each format.

use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};

/// MX formats scale one block of 32 values.
pub const MX_GROUP_SIZE: i64 = 32;
/// `fp8.h` clamps the E8M0 exponent to this range before biasing it by 127.
pub(crate) const E8M0_EXPONENT_MIN: i32 = -127;
pub(crate) const E8M0_EXPONENT_MAX: i32 = 127;

/// Host bytes one row chunk may hold as `f32` before the encoder splits it.
const CHUNK_BYTE_BUDGET: usize = 64 << 20;

/// `floor(log2(x))` for a finite `x > 0`, read straight off the exponent field.
#[inline]
pub fn log2_floor(x: f32) -> i32 {
    let bits = x.to_bits();
    let biased = ((bits >> 23) & 0xFF) as i32;
    if biased == 0 {
        // Subnormal. Every subnormal is below 2^-126, so the exponent clamp
        // below pins it to the floor of the E8M0 range regardless.
        return E8M0_EXPONENT_MIN;
    }
    biased - 127
}

/// The E8M0 exponent `fp8_e8m0(x)` stores, computed exactly. Since upstream
/// 02adf7b21 MLX's quantize raises it by one when it decodes below `x`.
///
/// `fp8.h` takes `int(round(log2(x)))` through `metal::log2`, an
/// approximation. Splitting `x` into `m * 2^e` with `m` in `[1, 2)` reaches the
/// same decision without one: `round(e + log2(m))` is `e + 1` exactly when
/// `m >= sqrt(2)`, and `log2(m)` is never exactly 0.5 for a finite mantissa, so
/// the tie `metal::round` would have to break cannot occur.
#[inline]
pub fn e8m0_exponent(x: f32) -> i32 {
    let floor = log2_floor(x);
    if floor == E8M0_EXPONENT_MIN {
        return floor;
    }
    let mantissa = (x.to_bits() & 0x007F_FFFF) as f64 / 8_388_608.0;
    if 1.0 + mantissa >= std::f64::consts::SQRT_2 {
        floor + 1
    } else {
        floor
    }
}

/// `ceil(log2(x))` for a finite `x > 0`.
///
/// The smallest E8M0 exponent whose power of two is at or above `x`, so a block
/// scaled by it can never push its own maximum past the element format's top
/// code.
#[inline]
pub fn e8m0_ceil_exponent(x: f32) -> i32 {
    let floor = log2_floor(x);
    if floor == E8M0_EXPONENT_MIN {
        return floor;
    }
    if x.to_bits() & 0x007F_FFFF == 0 {
        floor
    } else {
        floor + 1
    }
}

/// The scale one E8M0 byte dequantizes to *as the quantize kernel divides by
/// it*.
///
/// `fp8.h`'s `operator float()` hands back `0x00400000` for byte 0, which is
/// 2^-127 — an f32 subnormal. Metal flushes subnormals to zero, so the kernel's
/// own `scale == 0 ? 0.0f : w / scale` guard fires and the whole block is
/// written as zero codes. Byte 0 therefore means an all-zero block, and an
/// encoder that divides by a live 2^-127 instead emits real codes where MLX
/// emits none. Byte 0xFF decodes to infinity, which drives every element to
/// zero through the division rather than through the guard, so it needs no
/// special case.
///
/// Byte 0 is not a corner case only reachable from an all-zero block: any block
/// whose `amax / element_max` underflows to an f32 subnormal lands on it, and a
/// real Qwen3.5 GDN `in_proj_qkv` has whole rows of them.
#[inline]
pub fn e8m0_decode(byte: u8) -> f32 {
    if byte == 0 {
        0.0
    } else {
        f32::from_bits((byte as u32) << 23)
    }
}

/// The kernel's `scale == 0 ? 0.0f : w / scale`.
#[inline]
pub(crate) fn scaled(value: f32, scale: f32) -> f32 {
    if scale == 0.0 { 0.0 } else { value / scale }
}

/// The E8M0 byte MLX writes for a block whose `amax / element_max` is not a
/// positive finite number.
///
/// `fp8.h` maps a non-finite input to byte 0xFF and a non-positive one to byte
/// 0; `log2(0)` lands on that same byte 0 through the exponent clamp.
#[inline]
pub(crate) fn e8m0_degenerate_byte(target: f32) -> u8 {
    if target.is_finite() { 0 } else { 0xFF }
}

/// Read `slice` as `f32` without losing the sign of a negative zero.
///
/// BF16 and F16 are extracted via raw `uint16` bits so `-0.0` preserves its
/// sign bit and no extra GPU cast allocation is created; F32 copies directly
/// into a `Vec<f32>`.
fn slice_to_f32(slice: &MxArray) -> Result<Vec<f32>> {
    match slice.dtype()? {
        DType::BFloat16 => Ok(slice
            .to_uint16_native()?
            .into_iter()
            .map(|bits| f32::from_bits((bits as u32) << 16))
            .collect()),
        DType::Float16 => Ok(slice
            .to_uint16_native()?
            .into_iter()
            .map(|bits| half::f16::from_bits(bits).to_f32())
            .collect()),
        DType::Float32 => slice.to_float32_vec(),
        _ => slice.astype(DType::Float32)?.to_float32_vec(),
    }
}

/// Parallelize `encode_rows` across whole 32-element MX blocks when the chunk
/// is large enough to amortize thread dispatch.
fn encode_values_parallel(
    values: &[f32],
    values_per_word: usize,
    packed_out: &mut Vec<u32>,
    scales_out: &mut Vec<u8>,
    encode_rows: &(impl Fn(&[f32], &mut Vec<u32>, &mut Vec<u8>) + Sync),
) {
    let block_elems = MX_GROUP_SIZE as usize;
    let num_blocks = values.len() / block_elems;
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(num_blocks)
        .max(1);
    if threads == 1 || values.len() < 16 * 1024 {
        encode_rows(values, packed_out, scales_out);
        return;
    }

    let chunk_blocks = num_blocks.div_ceil(threads);
    let chunk_elems = chunk_blocks * block_elems;
    let num_chunks = values.len().div_ceil(chunk_elems);
    let mut partials: Vec<(Vec<u32>, Vec<u8>)> = vec![(Vec::new(), Vec::new()); num_chunks];

    std::thread::scope(|scope| {
        for (in_chunk, out_slot) in values.chunks(chunk_elems).zip(partials.iter_mut()) {
            scope.spawn(move || {
                let (p, s) = out_slot;
                p.reserve(in_chunk.len() / values_per_word);
                s.reserve(in_chunk.len() / block_elems);
                encode_rows(in_chunk, p, s);
            });
        }
    });

    for (p, s) in partials {
        packed_out.extend_from_slice(&p);
        scales_out.extend_from_slice(&s);
    }
}

/// Drive one of the MX encoders over a 2-D dense or 3-D expert-stack weight.
///
/// For source `weight[..., K]`, emits packed `Uint32 [..., K / values_per_word]`
/// and `Uint8 [..., K / 32]` E8M0 scale bytes. There is no `.biases` tensor.
/// `encode_rows` receives a whole number of blocks and appends the packed words
/// and one scale byte per block.
pub(crate) fn quantize_mx(
    weight: &MxArray,
    mode: &str,
    values_per_word: i64,
    key_for_error: &str,
    encode_rows: impl Fn(&[f32], &mut Vec<u32>, &mut Vec<u8>) + Sync,
) -> Result<(MxArray, MxArray)> {
    if !matches!(
        weight.dtype()?,
        DType::Float32 | DType::Float16 | DType::BFloat16
    ) {
        return Err(Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' requires a floating source weight, got {:?}",
            weight.dtype()?
        )));
    }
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
    if last <= 0 || last % MX_GROUP_SIZE != 0 {
        return Err(Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' needs a last dimension divisible by \
             {MX_GROUP_SIZE}, got {shape:?}"
        )));
    }

    let mut packed_shape = shape.clone();
    let mut scales_shape = shape.clone();
    *packed_shape.last_mut().ok_or_else(|| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' got an empty shape"
        ))
    })? = last / values_per_word;
    *scales_shape.last_mut().ok_or_else(|| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' got an empty shape"
        ))
    })? = last / MX_GROUP_SIZE;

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
    let vpw = usize::try_from(values_per_word).map_err(|_| {
        Error::from_reason(format!(
            "{mode} quantization for '{key_for_error}' invalid values_per_word {values_per_word}"
        ))
    })?;
    let mut packed = Vec::with_capacity(total_elems / vpw);
    let mut scales = Vec::with_capacity(total_elems / (MX_GROUP_SIZE as usize));

    // One host f32 copy at a time. A 3-D expert stack is what makes this
    // mandatory: read whole, it would be gigabytes before a single byte is
    // packed.
    let chunk = ((CHUNK_BYTE_BUDGET as i64 / (per_leading.max(1) * 4)).max(1)).min(leading);
    if chunk >= leading {
        let values = slice_to_f32(weight)?;
        encode_values_parallel(&values, vpw, &mut packed, &mut scales, &encode_rows);
        drop(values);
    } else {
        let mut start = 0i64;
        while start < leading {
            let end = (start + chunk).min(leading);
            let source = weight.slice_axis(0, start, end)?;
            let values = slice_to_f32(&source)?;
            drop(source);

            encode_values_parallel(&values, vpw, &mut packed, &mut scales, &encode_rows);
            drop(values);

            crate::array::memory::synchronize_and_clear_cache();
            start = end;
        }
    }

    Ok((
        MxArray::from_uint32(&packed, &packed_shape)?,
        MxArray::from_uint8(&scales, &scales_shape)?,
    ))
}
