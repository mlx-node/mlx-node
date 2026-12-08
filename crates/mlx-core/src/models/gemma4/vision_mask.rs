//! Blockwise bidirectional attention overlay for unified Gemma 4 vision
//! prefill.
//!
//! Ports mlx-vlm `gemma4/language.py::_block_sequence_ids_for_mask` and
//! `_apply_blockwise_bidirectional_overlay`. During a unified-vision prefill the
//! training-time invariant `use_bidirectional_attention == "vision"` makes every
//! contiguous image-token run attend to itself bidirectionally, on top of the
//! base causal/sliding mask. Text positions stay causal.
//!
//! Masks here follow MLX boolean semantics (`true = keep`), matching
//! [`create_sliding_mask`] and `crate::array::mask::create_causal_mask`. The
//! overlay is `base_mask | same_block`, exactly as the reference.

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

/// Whether the unified-vision bidirectional overlay should be applied for a
/// prefill.
///
/// Ports the mlx-vlm gate (`gemma4/language.py::_make_masks`): the vision block
/// overlay is enabled only for a unified checkpoint trained with
/// `use_bidirectional_attention == "vision"`, on a real prefill (`seq_len > 1`),
/// when image tokens are present AND no audio tokens are present. Mixed
/// image+audio prompts stay PURELY causal — audio spans are sequential and the
/// vision block overlay would otherwise dominate. With audio never in the stream
/// today this only narrows on `has_audio`; it is wired now for correctness.
pub fn vision_overlay_active(
    is_unified: bool,
    use_bidirectional_vision: bool,
    has_image: bool,
    has_audio: bool,
    seq_len: usize,
) -> bool {
    is_unified && use_bidirectional_vision && has_image && !has_audio && seq_len > 1
}

/// Per-position image-token indicator for the expanded prompt: `1` where the
/// token equals `image_token_id`, else `0`. Shaped `[1, seq_len]` int32.
///
/// This is the `mm_token_type_ids` the overlay consumes. Video (2) and audio
/// (3) are not produced in the image-only unified path; only image (1) is set.
pub fn build_image_token_type_ids(tokens: &[u32], image_token_id: u32) -> Result<MxArray> {
    let ids: Vec<i32> = tokens
        .iter()
        .map(|&t| i32::from(t == image_token_id))
        .collect();
    MxArray::from_int32(&ids, &[1, ids.len() as i64])
}

/// `_block_sequence_ids_for_mask`: assign each contiguous image run a 0-based
/// group id; non-image positions are `-1`.
///
/// `mm_token_type_ids` is `[1, seq_len]` int32 (1 = image). Returns `[1, seq_len]`
/// int32 block ids.
pub fn block_sequence_ids(mm_token_type_ids: &MxArray) -> Result<MxArray> {
    let mm = mm_token_type_ids.astype(DType::Int32)?;
    // is_vision = (type == 1) | (type == 2). Image-only path uses 1; keep 2 for
    // faithfulness even though the builder never emits it in Phase 2b.
    let one = MxArray::scalar_int(1)?;
    let two = MxArray::scalar_int(2)?;
    let is_one = mm.equal(&one)?;
    let is_two = mm.equal(&two)?;
    let is_vision = is_one.logical_or(&is_two)?;

    let seq_len = mm.shape_at(1)?;
    // prev = is_vision shifted right by 1 (prepend false).
    let prev = if seq_len <= 1 {
        // Nothing to shift; every "previous" is false → starts == is_vision.
        let zeros = MxArray::from_int32(&vec![0; seq_len as usize], &[1, seq_len])?;
        zeros.equal(&one)? // all false, bool dtype
    } else {
        let head_false = MxArray::from_int32(&[0], &[1, 1])?.equal(&one)?; // [1,1] false
        let body = is_vision.slice_axis(1, 0, seq_len - 1)?;
        MxArray::concatenate_many(vec![&head_false, &body], Some(1))?
    };

    // starts = is_vision & !prev
    let not_prev = prev.logical_not()?;
    let starts = is_vision.logical_and(&not_prev)?;

    // group_ids = cumsum(starts as int, axis=1) - 1
    let starts_int = starts.astype(DType::Int32)?;
    let cumsum = starts_int.cumsum(1)?;
    let one_i = MxArray::scalar_int(1)?;
    let group_ids = cumsum.sub(&one_i)?;

    // where(is_vision, group_ids, -1)
    let neg_one = MxArray::scalar_int(-1)?;
    let neg_one_b = neg_one.broadcast_to(&group_ids.shape()?)?;
    is_vision.where_(&group_ids, &neg_one_b)
}

/// `_apply_blockwise_bidirectional_overlay`: force `true` (keep) wherever the
/// query and key sit in the SAME image run, on top of `base_mask`.
///
/// `base_mask` is a boolean keep-mask broadcastable to `[1, 1, L, L]` (true =
/// allowed), `mm_token_type_ids` is `[1, L]`. Returns `base_mask | same_block`.
/// When the type-id length does not match the base mask's key dimension the
/// base mask is returned unchanged (mirrors the reference guard).
pub fn apply_bidirectional_vision_overlay(
    base_mask: &MxArray,
    mm_token_type_ids: &MxArray,
) -> Result<MxArray> {
    let key_len = base_mask.shape_at(base_mask.ndim()? - 1)?;
    if mm_token_type_ids.shape_at(1)? != key_len {
        return Ok(base_mask.clone());
    }

    let block_ids = block_sequence_ids(mm_token_type_ids)?; // [1, L]
    // q_blocks = [1, L, 1], k_blocks = [1, 1, L]
    let q_blocks = block_ids.expand_dims(-1)?;
    let k_blocks = block_ids.expand_dims(-2)?;

    let neg_one = MxArray::scalar_int(-1)?;
    let q_is_vision = q_blocks.not_equal(&neg_one)?;
    let same_idx = q_blocks.equal(&k_blocks)?;
    let same_block = q_is_vision.logical_and(&same_idx)?; // [1, L, L]

    // base_mask is [..., 1, 1, L, L]; same_block needs a head axis → [1, 1, L, L].
    let same_block = same_block.expand_dims(1)?;
    base_mask.logical_or(&same_block)
}
