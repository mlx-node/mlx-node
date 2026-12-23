//! Image placeholders and three-axis positions shared by Qwen chat models.
use super::processing::{QwenImageProcessor, merged_image_token_count};
use crate::array::MxArray;
use crate::engine::vision::extract_images_from_messages;
use crate::tokenizer::ChatMessage;
use napi::bindgen_prelude::*;
use std::sync::Arc;

pub const IMAGE_TOKEN_ID: i32 = 248056;

/// Compute the per-image merged-token count from a processed grid_thw
/// array. Each entry is the number of `IMAGE_TOKEN_ID` slots that image
/// must occupy in the prompt so the vision embeddings align 1:1 with the
/// corresponding token positions.
pub fn compute_image_token_counts_per_image(
    grid: &MxArray,
    spatial_merge_size: i32,
) -> Result<Vec<usize>> {
    grid.eval();
    let grid_data = grid.to_int32()?;
    let mut counts = Vec::with_capacity(grid_data.len() / 3);
    for i in 0..(grid_data.len() / 3) {
        let t = grid_data[i * 3];
        let h = grid_data[i * 3 + 1];
        let w = grid_data[i * 3 + 2];
        counts.push(merged_image_token_count(t, h, w, spatial_merge_size)?);
    }
    Ok(counts)
}

/// Return the exact length produced by [`inject_image_placeholders`] without
/// allocating the expanded token vector.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn expanded_image_prompt_len(
    tokens: &[u32],
    per_image_token_counts: &[usize],
) -> Result<usize> {
    expanded_image_prompt_len_with_token_id_impl(tokens, per_image_token_counts, IMAGE_TOKEN_ID)
}

/// Return the exact length produced by [`inject_image_placeholders`] without
/// allocating the expanded token vector.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn expanded_image_prompt_len(
    tokens: &[u32],
    per_image_token_counts: &[usize],
) -> Result<usize> {
    expanded_image_prompt_len_with_token_id_impl(tokens, per_image_token_counts, IMAGE_TOKEN_ID)
}

/// Like [`expanded_image_prompt_len`], using a caller-specified `image_token_id`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn expanded_image_prompt_len_with_token_id(
    tokens: &[u32],
    per_image_token_counts: &[usize],
    image_token_id: i32,
) -> Result<usize> {
    expanded_image_prompt_len_with_token_id_impl(tokens, per_image_token_counts, image_token_id)
}

/// Like [`expanded_image_prompt_len`], using a caller-specified `image_token_id`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn expanded_image_prompt_len_with_token_id(
    tokens: &[u32],
    per_image_token_counts: &[usize],
    image_token_id: i32,
) -> Result<usize> {
    expanded_image_prompt_len_with_token_id_impl(tokens, per_image_token_counts, image_token_id)
}

fn expanded_image_prompt_len_with_token_id_impl(
    tokens: &[u32],
    per_image_token_counts: &[usize],
    image_token_id: i32,
) -> Result<usize> {
    let image_token = u32::try_from(image_token_id).map_err(|_| {
        Error::from_reason(format!(
            "image_token_id must be non-negative, got {image_token_id}"
        ))
    })?;
    let total = per_image_token_counts
        .iter()
        .try_fold(0usize, |sum, count| {
            sum.checked_add(*count)
                .ok_or_else(|| Error::from_reason("expanded image prompt length overflow"))
        })?;
    if total == 0 {
        return Ok(tokens.len());
    }

    let existing = tokens.iter().filter(|&&token| token == image_token).count();
    if existing == per_image_token_counts.len() {
        return tokens
            .len()
            .checked_add(total)
            .and_then(|len| len.checked_sub(existing))
            .ok_or_else(|| Error::from_reason("expanded image prompt length overflow"));
    }
    if existing == total {
        return Ok(tokens.len());
    }

    Err(image_placeholder_shape_error(
        existing,
        per_image_token_counts.len(),
        total,
    ))
}

/// CPU-only prompt planner shared by Qwen chat wrappers.
///
/// It reads encoded image dimensions and applies the loaded Qwen processor's
/// smart-resize geometry, but never creates normalized pixel tensors, MLX
/// arrays, vision features, or KV state.
pub fn plan_expanded_image_prompt_len(
    image_processor: &QwenImageProcessor,
    spatial_merge_size: i32,
    tokens: &[u32],
    images: &[Vec<u8>],
) -> Result<usize> {
    let image_refs: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    let counts = image_processor.plan_merged_token_counts(&image_refs, spatial_merge_size)?;
    expanded_image_prompt_len(tokens, &counts)
}

/// Ensure the tokenized prompt contains the right number of
/// `IMAGE_TOKEN_ID` placeholders — one per vision patch, in the order
/// produced by the chat template.
///
/// Two input shapes are accepted:
///
/// 1. **Template emitted one `<|image_pad|>` per image** (the proper
///    Qwen VLM shape, produced by
///    `tokenizer::serialize_message_for_jinja` when the user turn
///    carries images). Each placeholder is expanded in-place to its
///    image's grid count. This keeps the vision tokens inside the user
///    turn — `get_rope_index` builds correct M-RoPE positions and the
///    model attends to the image in-context.
///
/// 2. **Template already emitted the fully expanded count** (non-Qwen
///    templates that inline the full patch run). Pass through unchanged.
///
///
/// Missing or mismatched markers are rejected. The checkpoint's chat
/// template owns marker placement; inserting a fallback run after BOS would
/// move vision tokens outside the user turn and produce invalid M-RoPE
/// positions.
pub fn inject_image_placeholders(
    tokens: &[u32],
    per_image_token_counts: &[usize],
) -> Result<Vec<u32>> {
    inject_image_placeholders_with_token_id(tokens, per_image_token_counts, IMAGE_TOKEN_ID)
}

/// Like [`inject_image_placeholders`], using a caller-specified `image_token_id`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn inject_image_placeholders_with_token_id(
    tokens: &[u32],
    per_image_token_counts: &[usize],
    image_token_id: i32,
) -> Result<Vec<u32>> {
    inject_image_placeholders_with_token_id_impl(tokens, per_image_token_counts, image_token_id)
}

/// Like [`inject_image_placeholders`], using a caller-specified `image_token_id`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn inject_image_placeholders_with_token_id(
    tokens: &[u32],
    per_image_token_counts: &[usize],
    image_token_id: i32,
) -> Result<Vec<u32>> {
    inject_image_placeholders_with_token_id_impl(tokens, per_image_token_counts, image_token_id)
}

fn inject_image_placeholders_with_token_id_impl(
    tokens: &[u32],
    per_image_token_counts: &[usize],
    image_token_id: i32,
) -> Result<Vec<u32>> {
    let image_token = u32::try_from(image_token_id).map_err(|_| {
        Error::from_reason(format!(
            "image_token_id must be non-negative, got {image_token_id}"
        ))
    })?;
    let expanded_len =
        expanded_image_prompt_len_with_token_id(tokens, per_image_token_counts, image_token_id)?;
    let existing = tokens.iter().filter(|&&t| t == image_token).count();
    if per_image_token_counts.iter().all(|&n| n == 0) || existing != per_image_token_counts.len() {
        return Ok(tokens.to_vec());
    }
    let mut expanded = Vec::with_capacity(expanded_len);
    let mut counts = per_image_token_counts.iter();
    for &token in tokens {
        if token == image_token {
            // The length validator established one placeholder per image.
            let count = *counts.next().ok_or_else(|| {
                Error::from_reason("image placeholder has no matching image token count")
            })?;
            expanded.extend(std::iter::repeat_n(token, count));
        } else {
            expanded.push(token);
        }
    }
    Ok(expanded)
}

fn image_placeholder_shape_error(
    existing: usize,
    image_count: usize,
    expanded_count: usize,
) -> Error {
    if existing == 0 {
        Error::from_reason(format!(
            "model chat template emitted no image placeholder tokens for {image_count} image(s); \
expected {image_count} unexpanded marker(s) or {expanded_count} already-expanded marker(s)"
        ))
    } else {
        Error::from_reason(format!(
            "model chat template emitted {existing} image placeholder token(s) for {image_count} \
image(s); expected {image_count} unexpanded marker(s) or {expanded_count} already-expanded marker(s)"
        ))
    }
}

/// Compute M-RoPE position IDs for VLM
///
/// Text tokens get sequential positions [0, 1, 2, ...].
/// Image tokens get 2D spatial positions based on grid_thw.
///
/// Returns (position_ids [3, B, T], rope_deltas)
pub fn get_rope_index(
    input_ids: &MxArray,
    image_grid_thw: Option<&MxArray>,
    spatial_merge_size: i32,
    image_token_id: i32,
) -> Result<(MxArray, i64)> {
    let shape = input_ids.shape()?;
    let batch_size = shape[0];
    let seq_len = shape[1];

    // If no images, use simple sequential positions
    let Some(grid_thw) = image_grid_thw else {
        let pos = MxArray::arange(0.0, seq_len as f64, Some(1.0), None)?;
        let pos = pos.reshape(&[1, 1, seq_len])?;
        let position_ids = MxArray::tile(&pos, &[3, batch_size as i32, 1])?;
        return Ok((position_ids, 0));
    };
    let input_ids_data = input_ids.to_int32()?;
    grid_thw.eval();
    let grid_data = grid_thw.to_int32()?;

    let mut all_position_ids: Vec<Vec<i64>> = vec![Vec::new(); 3];

    for batch_idx in 0..batch_size as usize {
        let start = batch_idx * seq_len as usize;
        let end = start + seq_len as usize;
        let batch_tokens: Vec<i32> = input_ids_data[start..end].to_vec();

        // History can contain image runs separated by text. Retain every
        // gap when pairing the expanded placeholders with their image grids.
        let mut image_runs: Vec<(usize, usize)> = Vec::new();
        {
            let mut i = 0;
            while i < batch_tokens.len() {
                if batch_tokens[i] == image_token_id {
                    let start = i;
                    while i < batch_tokens.len() && batch_tokens[i] == image_token_id {
                        i += 1;
                    }
                    image_runs.push((start, i));
                } else {
                    i += 1;
                }
            }
        }

        if image_runs.is_empty() {
            for i in 0..seq_len {
                all_position_ids[0].push(i);
                all_position_ids[1].push(i);
                all_position_ids[2].push(i);
            }
            continue;
        }

        let num_images = grid_data.len() / 3;
        if num_images == 0 || grid_data.len() % 3 != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("grid_data must have 3N elements, got {}", grid_data.len()),
            ));
        }

        // Calculate token info for each image
        let mut image_token_info: Vec<(i64, i64, i64, usize)> = Vec::new();
        let mut total_expected_tokens = 0usize;

        for img_idx in 0..num_images {
            let t = grid_data[img_idx * 3] as i64;
            let h = grid_data[img_idx * 3 + 1] as i64;
            let w = grid_data[img_idx * 3 + 2] as i64;

            let llm_grid_t = t;
            let llm_grid_h = h / spatial_merge_size as i64;
            let llm_grid_w = w / spatial_merge_size as i64;
            let num_tokens = (llm_grid_t * llm_grid_h * llm_grid_w) as usize;

            image_token_info.push((llm_grid_t, llm_grid_h, llm_grid_w, num_tokens));
            total_expected_tokens += num_tokens;
        }

        let total_image_tokens: usize = image_runs.iter().map(|(s, e)| e - s).sum();
        if total_expected_tokens != total_image_tokens {
            return Err(Error::new(
                Status::GenericFailure,
                format!(
                    "Image token count mismatch: expected {} from grid, found {} in prompt",
                    total_expected_tokens, total_image_tokens,
                ),
            ));
        }

        // Two token layouts are valid here:
        //
        //  (a) N runs, one per image — the proper Qwen VLM shape after
        //      the tokenizer serialiser emits a `{type:"image"}` part
        //      per image and `inject_image_placeholders` expands each
        //      marker in place. Per-run length must match its grid.
        //
        //  (b) 1 big run whose length equals the grids' total — a
        //      checkpoint template may emit the fully expanded markers
        //      as one contiguous span. No text gap sits between images
        //      in this layout, so the position walk collapses consecutive
        //      sub-runs into one span without emitting interior text.
        //
        // We canonicalise both into a `per_image_offsets: Vec<(start,
        // grid_info)>` list of length `num_images` and feed it to the
        // position walk below. Any other shape is ambiguous (we'd have
        // to guess which grid goes with which run) — reject it.
        let per_image_offsets: Vec<(usize, (i64, i64, i64, usize))> = if image_runs.len()
            == num_images
        {
            // Case (a): validate per-run length, then pair by ordinal.
            for (run_idx, (run_start, run_end)) in image_runs.iter().enumerate() {
                let expected = image_token_info[run_idx].3;
                let actual = run_end - run_start;
                if expected != actual {
                    return Err(Error::new(
                        Status::GenericFailure,
                        format!(
                            "Image run {run_idx} has {actual} placeholder tokens but its grid expects {expected}",
                        ),
                    ));
                }
            }
            image_runs
                .iter()
                .zip(image_token_info.iter().copied())
                .map(|((start, _), info)| (*start, info))
                .collect()
        } else if image_runs.len() == 1 {
            // Case (b): already-expanded contiguous span — synthesise
            // per-image start offsets by walking `image_token_info`
            // lengths from the single run's start. Total was already
            // validated above.
            let big_start = image_runs[0].0;
            let mut offsets = Vec::with_capacity(num_images);
            let mut cursor = big_start;
            for info in image_token_info.iter().copied() {
                offsets.push((cursor, info));
                cursor += info.3;
            }
            offsets
        } else {
            return Err(Error::new(
                Status::GenericFailure,
                format!(
                    "Image run layout mismatch: prompt carries {} contiguous image-token runs but {} images \
                     were processed; expected either one run per image or a single contiguous fallback run \
                     containing every image's tokens.",
                    image_runs.len(),
                    num_images,
                ),
            ));
        };

        // End of the last image token in the token stream — everything
        // beyond is trailing text. For case (a) this is the last run's
        // end; for case (b) it's the shared run's end. In both cases
        // it equals the end of the validated non-empty `image_runs` list.
        let last_image_end = image_runs
            .last()
            .ok_or_else(|| Error::from_reason("image run validation lost its non-empty run"))?
            .1;

        // Emit positions by walking the sequence: text gap, image,
        // text gap, image, … final text gap. `current_pos` carries the
        // M-RoPE counter forward across both text and image segments so
        // every token gets a monotonically non-decreasing position id
        // in each axis. Synthesised case-(b) sub-runs sit back-to-back
        // so their text-gap loops iterate zero times between them —
        // the walk collapses naturally.
        let mut cursor: usize = 0;
        let mut current_pos: i64 = 0;

        for (run_start, info) in per_image_offsets.iter().copied() {
            // Text gap before this image run (zero-length for adjacent
            // case-(b) sub-runs after the first).
            for _ in cursor..run_start {
                all_position_ids[0].push(current_pos);
                all_position_ids[1].push(current_pos);
                all_position_ids[2].push(current_pos);
                current_pos += 1;
            }

            // Spatial positions for the image at this run
            let (llm_grid_t, llm_grid_h, llm_grid_w, count) = info;
            let image_base = current_pos;
            for t_idx in 0..llm_grid_t {
                for h_idx in 0..llm_grid_h {
                    for w_idx in 0..llm_grid_w {
                        all_position_ids[0].push(image_base + t_idx);
                        all_position_ids[1].push(image_base + h_idx);
                        all_position_ids[2].push(image_base + w_idx);
                    }
                }
            }
            let max_axis = std::cmp::max(
                llm_grid_t - 1,
                std::cmp::max(llm_grid_h - 1, llm_grid_w - 1),
            );
            current_pos = image_base + max_axis + 1;
            cursor = run_start + count;
        }

        // Trailing text after the last image (run in case (a), sub-run
        // end in case (b) — both resolve to `last_image_end`).
        debug_assert_eq!(cursor, last_image_end);
        let _ = last_image_end;
        for _ in cursor..seq_len as usize {
            all_position_ids[0].push(current_pos);
            all_position_ids[1].push(current_pos);
            all_position_ids[2].push(current_pos);
            current_pos += 1;
        }
    }

    // Convert to MxArray [3, batch, seq_len]
    let t_positions: Vec<i32> = all_position_ids[0].iter().map(|&x| x as i32).collect();
    let h_positions: Vec<i32> = all_position_ids[1].iter().map(|&x| x as i32).collect();
    let w_positions: Vec<i32> = all_position_ids[2].iter().map(|&x| x as i32).collect();

    let t_arr = MxArray::from_int32(&t_positions, &[batch_size, seq_len])?;
    let h_arr = MxArray::from_int32(&h_positions, &[batch_size, seq_len])?;
    let w_arr = MxArray::from_int32(&w_positions, &[batch_size, seq_len])?;

    let position_ids = MxArray::stack(vec![&t_arr, &h_arr, &w_arr], Some(0))?;

    // Decode offset must reference the GLOBAL max M-RoPE position, i.e. the max
    // over all three (t, h, w) axes — matching mlx-vlm's `llm_positions.max()`.
    // For an image the spatial (h, w) axes exceed the temporal one, so an
    // image-final prompt (no trailing text) would get a too-small delta if only
    // axis 0 were considered.
    let max_position = all_position_ids
        .iter()
        .flat_map(|axis| axis.iter().copied())
        .max()
        .unwrap_or(0);
    let rope_deltas = max_position + 1 - seq_len;

    Ok((position_ids, rope_deltas))
}

/// Pure-CPU M-RoPE 3D position computation for a single sequence, matching
/// [`get_rope_index`] bit-for-bit without allocating MLX arrays or incurring
/// CPU↔GPU sync roundtrips.
///
/// Returns `(positions, rope_deltas)` where `positions[i]` is `[t, h, w]` for
/// token `i` and `rope_deltas = max_position + 1 - tokens.len() as i64`
/// (or `0` when `tokens` is empty).
pub fn compute_rope_index_cpu(
    tokens: &[u32],
    grids_thw: &[[i32; 3]],
    spatial_merge_size: i32,
    image_token_id: i32,
) -> Result<(Vec<[i64; 3]>, i64)> {
    if spatial_merge_size <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("spatial_merge_size must be positive, got {spatial_merge_size}"),
        ));
    }
    let image_token_u32 = u32::try_from(image_token_id).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("image_token_id must be non-negative, got {image_token_id}"),
        )
    })?;

    let seq_len = tokens.len();
    if seq_len == 0 {
        return Ok((Vec::new(), 0));
    }
    let seq_len_i64 = i64::try_from(seq_len)
        .map_err(|_| Error::new(Status::InvalidArg, "token sequence length exceeds i64"))?;

    let mut image_runs: Vec<(usize, usize)> = Vec::new();
    {
        let mut i = 0;
        while i < seq_len {
            if tokens[i] == image_token_u32 {
                let start = i;
                while i < seq_len && tokens[i] == image_token_u32 {
                    i += 1;
                }
                image_runs.push((start, i));
            } else {
                i += 1;
            }
        }
    }

    if image_runs.is_empty() {
        let positions: Vec<[i64; 3]> = (0..seq_len).map(|i| [i as i64; 3]).collect();
        return Ok((positions, 0));
    }

    let num_images = grids_thw.len();
    if num_images == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "grid_data must have 3N elements, got 0",
        ));
    }

    let merge = i64::from(spatial_merge_size);
    let mut image_token_info: Vec<(i64, i64, i64, usize)> = Vec::with_capacity(num_images);
    let mut total_expected_tokens = 0usize;

    for &[t, h, w] in grids_thw {
        if t < 0 || h < 0 || w < 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("vision grid dimensions must be non-negative, got [{t}, {h}, {w}]"),
            ));
        }
        let llm_grid_t = i64::from(t);
        let llm_grid_h = i64::from(h) / merge;
        let llm_grid_w = i64::from(w) / merge;
        let num_tokens_i64 = llm_grid_t
            .checked_mul(llm_grid_h)
            .and_then(|n| n.checked_mul(llm_grid_w))
            .ok_or_else(|| Error::new(Status::InvalidArg, "vision grid token count overflow"))?;
        let num_tokens = usize::try_from(num_tokens_i64)
            .map_err(|_| Error::new(Status::InvalidArg, "vision grid token count overflow"))?;
        total_expected_tokens = total_expected_tokens
            .checked_add(num_tokens)
            .ok_or_else(|| Error::new(Status::InvalidArg, "total image token count overflow"))?;
        image_token_info.push((llm_grid_t, llm_grid_h, llm_grid_w, num_tokens));
    }

    let total_image_tokens: usize = image_runs.iter().map(|(s, e)| e - s).sum();
    if total_expected_tokens != total_image_tokens {
        return Err(Error::new(
            Status::GenericFailure,
            format!(
                "Image token count mismatch: expected {} from grid, found {} in prompt",
                total_expected_tokens, total_image_tokens,
            ),
        ));
    }

    let per_image_offsets: Vec<(usize, (i64, i64, i64, usize))> = if image_runs.len() == num_images
    {
        for (run_idx, (run_start, run_end)) in image_runs.iter().enumerate() {
            let expected = image_token_info[run_idx].3;
            let actual = run_end - run_start;
            if expected != actual {
                return Err(Error::new(
                    Status::GenericFailure,
                    format!(
                        "Image run {run_idx} has {actual} placeholder tokens but its grid expects {expected}",
                    ),
                ));
            }
        }
        image_runs
            .iter()
            .zip(image_token_info.iter().copied())
            .map(|((start, _), info)| (*start, info))
            .collect()
    } else if image_runs.len() == 1 {
        let big_start = image_runs[0].0;
        let mut offsets = Vec::with_capacity(num_images);
        let mut cursor = big_start;
        for info in image_token_info.iter().copied() {
            offsets.push((cursor, info));
            cursor = cursor
                .checked_add(info.3)
                .ok_or_else(|| Error::new(Status::InvalidArg, "M-RoPE image cursor overflow"))?;
        }
        offsets
    } else {
        return Err(Error::new(
            Status::GenericFailure,
            format!(
                "Image run layout mismatch: prompt carries {} contiguous image-token runs but {} images \
                 were processed; expected either one run per image or a single contiguous fallback run \
                 containing every image's tokens.",
                image_runs.len(),
                num_images,
            ),
        ));
    };

    let mut positions: Vec<[i64; 3]> = Vec::with_capacity(seq_len);
    let mut cursor: usize = 0;
    let mut current_pos: i64 = 0;
    let mut max_position: Option<i64> = None;

    for (run_start, (llm_grid_t, llm_grid_h, llm_grid_w, count)) in per_image_offsets {
        if cursor < run_start {
            let gap_len = i64::try_from(run_start - cursor)
                .map_err(|_| Error::new(Status::InvalidArg, "M-RoPE text gap overflow"))?;
            let gap_end = current_pos
                .checked_add(gap_len)
                .ok_or_else(|| Error::new(Status::InvalidArg, "M-RoPE position overflow"))?;
            for pos in current_pos..gap_end {
                positions.push([pos, pos, pos]);
            }
            let gap_max = gap_end - 1;
            max_position = Some(max_position.map_or(gap_max, |m| m.max(gap_max)));
            current_pos = gap_end;
        }

        let image_base = current_pos;
        let max_axis = std::cmp::max(
            llm_grid_t - 1,
            std::cmp::max(llm_grid_h - 1, llm_grid_w - 1),
        );
        let next_pos = image_base
            .checked_add(max_axis)
            .and_then(|p| p.checked_add(1))
            .ok_or_else(|| Error::new(Status::InvalidArg, "M-RoPE position overflow"))?;

        if count > 0 {
            for t_idx in 0..llm_grid_t {
                let t_pos = image_base + t_idx;
                for h_idx in 0..llm_grid_h {
                    let h_pos = image_base + h_idx;
                    for w_idx in 0..llm_grid_w {
                        positions.push([t_pos, h_pos, image_base + w_idx]);
                    }
                }
            }
            let img_max = image_base + max_axis;
            max_position = Some(max_position.map_or(img_max, |m| m.max(img_max)));
        }

        current_pos = next_pos;
        cursor = run_start
            .checked_add(count)
            .ok_or_else(|| Error::new(Status::InvalidArg, "M-RoPE image cursor overflow"))?;
    }

    if cursor < seq_len {
        let tail_len = i64::try_from(seq_len - cursor)
            .map_err(|_| Error::new(Status::InvalidArg, "M-RoPE tail gap overflow"))?;
        let tail_end = current_pos
            .checked_add(tail_len)
            .ok_or_else(|| Error::new(Status::InvalidArg, "M-RoPE position overflow"))?;
        for pos in current_pos..tail_end {
            positions.push([pos, pos, pos]);
        }
        let tail_max = tail_end - 1;
        max_position = Some(max_position.map_or(tail_max, |m| m.max(tail_max)));
    }

    debug_assert_eq!(positions.len(), seq_len);
    let rope_deltas = max_position
        .unwrap_or(0)
        .checked_add(1)
        .and_then(|p| p.checked_sub(seq_len_i64))
        .ok_or_else(|| Error::new(Status::InvalidArg, "M-RoPE delta overflow"))?;

    Ok((positions, rope_deltas))
}

mod rope_plan_vis {
    /// Pure-CPU deterministic M-RoPE plan computed from header-probed image grids
    /// and expanded token IDs, without decoding image pixels or allocating any
    /// full-prompt MLX position tensor.
    #[derive(Debug, Clone)]
    pub struct ImageRopePlan {
        /// `[run_start, run_end)` token span in `expanded_tokens` for each image.
        pub image_spans: Vec<(usize, usize)>,
        /// Header-probed `[t, h, w]` vision grid for each image, aligned 1:1
        /// with `image_spans`.
        pub(crate) image_grids: Vec<[i32; 3]>,
        /// Global M-RoPE delta (`max_position + 1 - seq_len`), bit-identical to
        /// [`super::get_rope_index`].
        pub rope_deltas: i64,
        /// Validated `(run_start, (llm_grid_t, llm_grid_h, llm_grid_w, count))`
        /// per image in token order.
        pub(super) per_image_offsets: Vec<(usize, (i64, i64, i64, usize))>,
        pub(super) seq_len: usize,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use rope_plan_vis::ImageRopePlan;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use rope_plan_vis::ImageRopePlan;

impl ImageRopePlan {
    /// Whether any image placeholder token lies at or after `suffix_start`.
    pub fn suffix_has_image(&self, suffix_start: usize) -> bool {
        self.image_spans.iter().any(|&(_, end)| end > suffix_start)
    }

    /// Build `[3, 1, suffix_len]` M-RoPE `position_ids` for the uncached suffix
    /// `[suffix_start..seq_len)`, bit-identical to slicing [`get_rope_index`]'s
    /// output along axis 2 at `suffix_start..seq_len`.
    pub fn build_suffix_position_ids(&self, suffix_start: usize) -> Result<MxArray> {
        if suffix_start >= self.seq_len {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "build_suffix_position_ids requires suffix_start ({suffix_start}) < seq_len ({})",
                    self.seq_len
                ),
            ));
        }
        let suffix_len = self.seq_len - suffix_start;
        let mut t_positions = Vec::with_capacity(suffix_len);
        let mut h_positions = Vec::with_capacity(suffix_len);
        let mut w_positions = Vec::with_capacity(suffix_len);

        if self.per_image_offsets.is_empty() {
            for idx in suffix_start..self.seq_len {
                let p = idx as i32;
                t_positions.push(p);
                h_positions.push(p);
                w_positions.push(p);
            }
        } else {
            let mut cursor: usize = 0;
            let mut current_pos: i64 = 0;

            for (run_start, (llm_grid_t, llm_grid_h, llm_grid_w, count)) in
                self.per_image_offsets.iter().copied()
            {
                if cursor < run_start {
                    let gap_len = run_start - cursor;
                    let skip = suffix_start.saturating_sub(cursor).min(gap_len);
                    current_pos += skip as i64;
                    for _ in (cursor + skip)..run_start {
                        let p = current_pos as i32;
                        t_positions.push(p);
                        h_positions.push(p);
                        w_positions.push(p);
                        current_pos += 1;
                    }
                }

                let run_end = run_start + count;
                let image_base = current_pos;
                let max_axis = std::cmp::max(
                    llm_grid_t - 1,
                    std::cmp::max(llm_grid_h - 1, llm_grid_w - 1),
                );
                if run_end > suffix_start {
                    let mut token_idx = run_start;
                    for t_idx in 0..llm_grid_t {
                        for h_idx in 0..llm_grid_h {
                            for w_idx in 0..llm_grid_w {
                                if token_idx >= suffix_start {
                                    t_positions.push((image_base + t_idx) as i32);
                                    h_positions.push((image_base + h_idx) as i32);
                                    w_positions.push((image_base + w_idx) as i32);
                                }
                                token_idx += 1;
                            }
                        }
                    }
                }
                current_pos = image_base + max_axis + 1;
                cursor = run_end;
            }

            if cursor < self.seq_len {
                let tail_len = self.seq_len - cursor;
                let skip = suffix_start.saturating_sub(cursor).min(tail_len);
                current_pos += skip as i64;
                for _ in (cursor + skip)..self.seq_len {
                    let p = current_pos as i32;
                    t_positions.push(p);
                    h_positions.push(p);
                    w_positions.push(p);
                    current_pos += 1;
                }
            }
        }

        let suffix_len_i64 = suffix_len as i64;
        let t_arr = MxArray::from_int32(&t_positions, &[1, suffix_len_i64])?;
        let h_arr = MxArray::from_int32(&h_positions, &[1, suffix_len_i64])?;
        let w_arr = MxArray::from_int32(&w_positions, &[1, suffix_len_i64])?;
        MxArray::stack(vec![&t_arr, &h_arr, &w_arr], Some(0))
    }
}

/// Compute the deterministic M-RoPE delta and per-image token spans directly
/// from `expanded_tokens` and header-probed `grids` (`[t, h, w]` per image) on
/// CPU, matching [`get_rope_index`] without pixel decode or full-prompt tensor
/// allocation.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn plan_rope_index_from_grids(
    expanded_tokens: &[u32],
    grids: &[[i32; 3]],
    spatial_merge_size: i32,
    image_token_id: i32,
) -> Result<ImageRopePlan> {
    plan_rope_index_from_grids_impl(expanded_tokens, grids, spatial_merge_size, image_token_id)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn plan_rope_index_from_grids(
    expanded_tokens: &[u32],
    grids: &[[i32; 3]],
    spatial_merge_size: i32,
    image_token_id: i32,
) -> Result<ImageRopePlan> {
    plan_rope_index_from_grids_impl(expanded_tokens, grids, spatial_merge_size, image_token_id)
}

fn plan_rope_index_from_grids_impl(
    expanded_tokens: &[u32],
    grids: &[[i32; 3]],
    spatial_merge_size: i32,
    image_token_id: i32,
) -> Result<ImageRopePlan> {
    let seq_len = expanded_tokens.len();
    let image_token_u32 = image_token_id as u32;

    let mut image_runs: Vec<(usize, usize)> = Vec::new();
    {
        let mut i = 0;
        while i < seq_len {
            if expanded_tokens[i] == image_token_u32 {
                let start = i;
                while i < seq_len && expanded_tokens[i] == image_token_u32 {
                    i += 1;
                }
                image_runs.push((start, i));
            } else {
                i += 1;
            }
        }
    }

    if image_runs.is_empty() {
        let max_position = if seq_len == 0 { 0 } else { seq_len as i64 - 1 };
        let rope_deltas = max_position + 1 - seq_len as i64;
        return Ok(ImageRopePlan {
            image_spans: Vec::new(),
            image_grids: Vec::new(),
            rope_deltas,
            per_image_offsets: Vec::new(),
            seq_len,
        });
    }

    let num_images = grids.len();
    if num_images == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "plan_rope_index_from_grids: prompt carries image tokens but grids is empty",
        ));
    }

    let mut image_token_info: Vec<(i64, i64, i64, usize)> = Vec::with_capacity(num_images);
    let mut total_expected_tokens = 0usize;
    for &[t, h, w] in grids {
        let llm_grid_t = i64::from(t);
        let llm_grid_h = i64::from(h) / i64::from(spatial_merge_size);
        let llm_grid_w = i64::from(w) / i64::from(spatial_merge_size);
        let num_tokens = (llm_grid_t * llm_grid_h * llm_grid_w) as usize;
        image_token_info.push((llm_grid_t, llm_grid_h, llm_grid_w, num_tokens));
        total_expected_tokens += num_tokens;
    }

    let total_image_tokens: usize = image_runs.iter().map(|(s, e)| e - s).sum();
    if total_expected_tokens != total_image_tokens {
        return Err(Error::new(
            Status::GenericFailure,
            format!(
                "Image token count mismatch: expected {} from grid, found {} in prompt",
                total_expected_tokens, total_image_tokens,
            ),
        ));
    }

    let per_image_offsets: Vec<(usize, (i64, i64, i64, usize))> = if image_runs.len() == num_images
    {
        for (run_idx, (run_start, run_end)) in image_runs.iter().enumerate() {
            let expected = image_token_info[run_idx].3;
            let actual = run_end - run_start;
            if expected != actual {
                return Err(Error::new(
                    Status::GenericFailure,
                    format!(
                        "Image run {run_idx} has {actual} placeholder tokens but its grid expects {expected}",
                    ),
                ));
            }
        }
        image_runs
            .iter()
            .zip(image_token_info.iter().copied())
            .map(|((start, _), info)| (*start, info))
            .collect()
    } else if image_runs.len() == 1 {
        let big_start = image_runs[0].0;
        let mut offsets = Vec::with_capacity(num_images);
        let mut cursor = big_start;
        for info in image_token_info.iter().copied() {
            offsets.push((cursor, info));
            cursor += info.3;
        }
        offsets
    } else {
        return Err(Error::new(
            Status::GenericFailure,
            format!(
                "Image run layout mismatch: prompt carries {} contiguous image-token runs but {} images \
                 were processed; expected either one run per image or a single contiguous fallback run \
                 containing every image's tokens.",
                image_runs.len(),
                num_images,
            ),
        ));
    };

    let image_spans: Vec<(usize, usize)> = per_image_offsets
        .iter()
        .map(|&(start, (_, _, _, count))| (start, start + count))
        .collect();

    let mut cursor: usize = 0;
    let mut current_pos: i64 = 0;
    let mut max_position: Option<i64> = None;
    for (run_start, (llm_grid_t, llm_grid_h, llm_grid_w, count)) in
        per_image_offsets.iter().copied()
    {
        if cursor < run_start {
            current_pos += (run_start - cursor) as i64;
            let gap_max = current_pos - 1;
            max_position = Some(max_position.map_or(gap_max, |m| m.max(gap_max)));
        }
        let image_base = current_pos;
        let max_axis = std::cmp::max(
            llm_grid_t - 1,
            std::cmp::max(llm_grid_h - 1, llm_grid_w - 1),
        );
        if count > 0 {
            let img_max = image_base + max_axis;
            max_position = Some(max_position.map_or(img_max, |m| m.max(img_max)));
        }
        current_pos = image_base + max_axis + 1;
        cursor = run_start + count;
    }
    if cursor < seq_len {
        current_pos += (seq_len - cursor) as i64;
        let tail_max = current_pos - 1;
        max_position = Some(max_position.map_or(tail_max, |m| m.max(tail_max)));
    }
    let rope_deltas = max_position.unwrap_or(0) + 1 - seq_len as i64;

    Ok(ImageRopePlan {
        image_spans,
        image_grids: grids.to_vec(),
        rope_deltas,
        per_image_offsets,
        seq_len,
    })
}

/// Merge image features into input embeddings at image token positions
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn merge_input_ids_with_image_features(
    image_token_id: i32,
    image_features: &MxArray,
    inputs_embeds: &MxArray,
    input_ids: &MxArray,
) -> Result<MxArray> {
    merge_input_ids_with_image_features_impl(
        image_token_id,
        image_features,
        inputs_embeds,
        input_ids,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn merge_input_ids_with_image_features(
    image_token_id: i32,
    image_features: &MxArray,
    inputs_embeds: &MxArray,
    input_ids: &MxArray,
) -> Result<MxArray> {
    merge_input_ids_with_image_features_impl(
        image_token_id,
        image_features,
        inputs_embeds,
        input_ids,
    )
}

fn merge_input_ids_with_image_features_impl(
    image_token_id: i32,
    image_features: &MxArray,
    inputs_embeds: &MxArray,
    input_ids: &MxArray,
) -> Result<MxArray> {
    let input_shape = input_ids.shape()?;
    if input_shape.len() != 2 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "input_ids must have shape [batch, seq_len], got {:?}",
                input_shape.as_ref()
            ),
        ));
    }
    let batch_size = input_shape[0];
    let seq_len = input_shape[1];
    let total_tokens = batch_size
        .checked_mul(seq_len)
        .ok_or_else(|| Error::from_reason("input_ids element count overflow"))?;
    let inputs_embeds_shape = inputs_embeds.shape()?;
    if inputs_embeds_shape.len() != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "inputs_embeds must have shape [batch, seq_len, hidden], got {:?}",
                inputs_embeds_shape.as_ref()
            ),
        ));
    }
    let hidden_dim = inputs_embeds_shape[2];

    if total_tokens == 0 || image_features.shape_at(0)? == 0 {
        return Ok(inputs_embeds.clone());
    }

    // Flatten `[B, T]` -> `[B * T]` so a single lazy `cumsum` assigns global
    // image-feature indices `0..N_0`, `N_0..N_0+N_1`, ... across all rows
    // without any blocking `mask_sum.to_int32()` GPU->CPU sync.
    let image_token = MxArray::scalar_int(image_token_id)?;
    let flat_mask = input_ids.equal(&image_token)?.reshape(&[total_tokens])?;

    let mask_int = flat_mask.astype(crate::array::DType::Int32)?;
    let cumsum = mask_int.cumsum(0)?;

    let ones = MxArray::scalar_int(1)?;
    let feature_indices = cumsum.sub(&ones)?;
    let zeros = MxArray::zeros(&[total_tokens], Some(crate::array::DType::Int32))?;
    let feature_indices = flat_mask.where_(&feature_indices, &zeros)?;

    let gathered_features = image_features.take(&feature_indices, 0)?;

    let flat_embeds = inputs_embeds.reshape(&[total_tokens, hidden_dim])?;
    let mask_expanded = flat_mask.reshape(&[total_tokens, 1])?;
    let mask_expanded = MxArray::broadcast_to(&mask_expanded, &[total_tokens, hidden_dim])?;

    let flat_output = mask_expanded.where_(&gathered_features, &flat_embeds)?;
    flat_output.reshape(&[batch_size, seq_len, hidden_dim])
}

/// Planned contiguous text and image runs for a single-sequence prompt
/// (`[1, tokens.len(), hidden_dim]`), computed purely on CPU.
pub(crate) struct PromptSplicePlan {
    /// Non-image tokens in appearance order (`tokens` with `image_token_id` removed).
    pub(crate) text_tokens: Vec<u32>,
    /// Contiguous text and image segments covering `tokens` in order.
    pub(crate) segments: Vec<PromptSpliceSegment>,
    /// Total count of `image_token_id` placeholders in `tokens`.
    pub(crate) image_token_count: usize,
}

#[derive(Clone, Copy)]
pub(crate) enum PromptSpliceSegment {
    Text { start: usize, len: usize },
    Image { start: usize, len: usize },
}

/// Partition a single-sequence token slice into contiguous text and image runs
/// on CPU so callers can embed only text tokens and splice vision features
/// without allocating dummy placeholder embeddings or synchronizing GPU->CPU.
pub(crate) fn plan_prompt_splice(tokens: &[u32], image_token_id: i32) -> Result<PromptSplicePlan> {
    let image_token = u32::try_from(image_token_id).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("image_token_id must be non-negative, got {image_token_id}"),
        )
    })?;
    let mut text_tokens = Vec::new();
    let mut segments = Vec::new();
    let mut image_token_count = 0usize;

    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == image_token {
            let img_start = image_token_count;
            let run_start = i;
            while i < tokens.len() && tokens[i] == image_token {
                i += 1;
            }
            let len = i - run_start;
            image_token_count += len;
            segments.push(PromptSpliceSegment::Image {
                start: img_start,
                len,
            });
        } else {
            let txt_start = text_tokens.len();
            let run_start = i;
            while i < tokens.len() && tokens[i] != image_token {
                text_tokens.push(tokens[i]);
                i += 1;
            }
            let len = i - run_start;
            segments.push(PromptSpliceSegment::Text {
                start: txt_start,
                len,
            });
        }
    }

    Ok(PromptSplicePlan {
        text_tokens,
        segments,
        image_token_count,
    })
}

/// Splice `[1, text_len, H]` text embeddings and `[image_len, H]` vision
/// features into `[1, text_len + image_len, H]` according to `plan`, with zero
/// GPU->CPU syncs and CPU-side placeholder count validation.
pub(crate) fn splice_planned_embeddings(
    plan: &PromptSplicePlan,
    text_embeds: Option<&MxArray>,
    image_features: &MxArray,
) -> Result<MxArray> {
    let actual_features = usize::try_from(image_features.shape_at(0)?)
        .map_err(|_| Error::from_reason("image_features has a negative row count"))?;
    if actual_features != plan.image_token_count {
        return Err(Error::from_reason(format!(
            "Image feature count mismatch: prompt has {} image placeholder tokens but vision encoder produced {} features",
            plan.image_token_count, actual_features
        )));
    }
    if plan.segments.is_empty() {
        return text_embeds
            .cloned()
            .ok_or_else(|| Error::from_reason("empty prompt splice missing text_embeds"));
    }

    let total_text = plan.text_tokens.len();
    let total_img = plan.image_token_count;
    let mut pieces: Vec<MxArray> = Vec::with_capacity(plan.segments.len());
    for &seg in &plan.segments {
        match seg {
            PromptSpliceSegment::Text { start, len } => {
                let te = text_embeds.ok_or_else(|| {
                    Error::from_reason("prompt splice requires text_embeds for text segment")
                })?;
                if start == 0 && len == total_text {
                    pieces.push(te.clone());
                } else {
                    pieces.push(te.slice_axis(1, start as i64, (start + len) as i64)?);
                }
            }
            PromptSpliceSegment::Image { start, len } => {
                let slice = if start == 0 && len == total_img {
                    image_features.clone()
                } else {
                    image_features.slice_axis(0, start as i64, (start + len) as i64)?
                };
                pieces.push(slice.expand_dims(0)?);
            }
        }
    }

    if pieces.len() == 1 {
        return Ok(pieces.remove(0));
    }

    // Fold in bounded chunks so pathological alternating patterns stay well
    // within MLX concatenate arity while normal 1..=31-image prompts complete
    // in a single concatenate_many call.
    const MAX_CONCAT_ARITY: usize = 64;
    while pieces.len() > 1 {
        let mut next = Vec::with_capacity(pieces.len().div_ceil(MAX_CONCAT_ARITY));
        for chunk in pieces.chunks(MAX_CONCAT_ARITY) {
            if chunk.len() == 1 {
                next.push(chunk[0].clone());
            } else {
                let refs: Vec<&MxArray> = chunk.iter().collect();
                next.push(MxArray::concatenate_many(refs, Some(1))?);
            }
        }
        pieces = next;
    }
    Ok(pieces.remove(0))
}

/// Probe `(width, height, max_decoded_bpp)` from image headers alone under
/// strict format and allocation bounds:
/// - Accepts only `{JPEG, PNG, GIF, WebP}`.
/// - Parses PNG `IHDR` directly from the first 33 bytes so `iCCP`/`zTXt`/`iTXt`
///   metadata chunks are never decompressed on the header-probing path, and
///   derives an upper bound on decoded bytes per pixel (`4` for 8-bit or 16-bit
///   grayscale/gray-alpha PNGs, `8` for 16-bit RGB/RGBA or unexpected >8-bit
///   PNGs to cover `Rgb16`, `Rgb16+tRNS -> Rgba16`, and `Rgba16` without
///   scanning past `IHDR`).
/// - Bounds JPEG/GIF/WebP header inspection to a 1 MiB `image::Limits` cap
///   (`max_decoded_bpp = 4`).
pub(super) fn probe_header_dimensions_and_max_bpp(bytes: &[u8]) -> Result<(u32, u32, u64)> {
    const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    const HEADER_PROBE_MAX_ALLOC: u64 = 1 << 20;

    let format = image::guess_format(&bytes[..bytes.len().min(64)])
        .map_err(|_| crate::vision::validate::image_processing_error("unsupported image format"))?;
    let (w, h, max_bpp) = match format {
        image::ImageFormat::Png => {
            if bytes.len() < 33
                || bytes[..8] != PNG_SIGNATURE
                || u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) != 13
                || &bytes[12..16] != b"IHDR"
            {
                return Err(crate::vision::validate::image_processing_error(
                    "invalid PNG header",
                ));
            }
            let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
            let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
            if w > i32::MAX as u32 || h > i32::MAX as u32 {
                return Err(crate::vision::validate::image_processing_error(
                    "invalid PNG dimensions",
                ));
            }
            let bit_depth = bytes[24];
            let color_type = bytes[25];
            let max_bpp = if bit_depth <= 8 || (bit_depth == 16 && matches!(color_type, 0 | 4)) {
                4
            } else {
                8
            };
            (w, h, max_bpp)
        }
        image::ImageFormat::Jpeg | image::ImageFormat::Gif | image::ImageFormat::WebP => {
            let mut reader = image::ImageReader::with_format(std::io::Cursor::new(bytes), format);
            let mut limits = image::Limits::default();
            limits.max_alloc = Some(HEADER_PROBE_MAX_ALLOC);
            reader.limits(limits);
            let (w, h) = reader
                .into_dimensions()
                .map_err(crate::vision::validate::image_processing_error)?;
            (w, h, 4)
        }
        _ => {
            return Err(crate::vision::validate::image_processing_error(
                "unsupported image format",
            ));
        }
    };
    if w == 0 || h == 0 {
        return Err(crate::vision::validate::image_processing_error(
            "image has zero dimensions",
        ));
    }
    Ok((w, h, max_bpp))
}

/// Probe `(width, height)` from image headers alone under strict format and
/// allocation bounds.
pub(super) fn probe_header_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    let (w, h, _) = probe_header_dimensions_and_max_bpp(bytes)?;
    Ok((w, h))
}

/// Optional admission budget, checked from encoded headers before image decode.
#[derive(Clone, Copy)]
pub struct ImageLimits {
    pub max_images: usize,
    pub max_pixels: u64,
    pub max_total_pixels: u64,
    pub max_encoded_bytes: usize,
    pub max_total_encoded_bytes: usize,
}
impl ImageLimits {
    /// Zero-copy check of image count, per-image encoded byte cap, and
    /// aggregate encoded byte budget across borrowed byte slices.
    pub fn validate_byte_budget<B: AsRef<[u8]>>(&self, images: &[B]) -> Result<()> {
        if images.len() > self.max_images {
            return Err(crate::vision::validate::image_processing_error(format!(
                "image count exceeds the {} image conversation budget",
                self.max_images
            )));
        }
        let mut total_bytes = 0usize;
        for bytes in images {
            let len = bytes.as_ref().len();
            if len > self.max_encoded_bytes {
                return Err(crate::vision::validate::image_processing_error(
                    "image exceeds the encoded byte budget",
                ));
            }
            total_bytes = total_bytes.checked_add(len).ok_or_else(|| {
                crate::vision::validate::image_processing_error(
                    "total image payload exceeds the encoded byte budget",
                )
            })?;
            if total_bytes > self.max_total_encoded_bytes {
                return Err(crate::vision::validate::image_processing_error(
                    "total image payload exceeds the encoded byte budget",
                ));
            }
        }
        Ok(())
    }

    /// Zero-copy check of image count, per-image encoded byte cap, and
    /// aggregate encoded byte budget directly over borrowed
    /// `ChatMessage::images` buffers BEFORE copying any bytes.
    pub fn validate_message_byte_budget(&self, messages: &[ChatMessage]) -> Result<()> {
        let mut count = 0usize;
        for msg in messages {
            if let Some(ref images) = msg.images {
                count = count.saturating_add(images.len());
                if count > self.max_images {
                    return Err(crate::vision::validate::image_processing_error(format!(
                        "image count exceeds the {} image conversation budget",
                        self.max_images
                    )));
                }
            }
        }
        let mut total_bytes = 0usize;
        for msg in messages {
            if let Some(ref images) = msg.images {
                for img in images {
                    let len = img.as_ref().len();
                    if len > self.max_encoded_bytes {
                        return Err(crate::vision::validate::image_processing_error(
                            "image exceeds the encoded byte budget",
                        ));
                    }
                    total_bytes = total_bytes.checked_add(len).ok_or_else(|| {
                        crate::vision::validate::image_processing_error(
                            "total image payload exceeds the encoded byte budget",
                        )
                    })?;
                    if total_bytes > self.max_total_encoded_bytes {
                        return Err(crate::vision::validate::image_processing_error(
                            "total image payload exceeds the encoded byte budget",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Validate count, per-image and aggregate byte caps, format allowlist,
    /// and per-image / aggregate pixel caps from headers alone, returning the
    /// probed `(width, height)` for each image so callers avoid re-parsing
    /// image headers.
    pub fn validate_dimensions(&self, images: &[Vec<u8>]) -> Result<Vec<(u32, u32)>> {
        self.validate_byte_budget(images)?;
        let mut dims = Vec::with_capacity(images.len());
        let mut total_pixels = 0u64;
        for bytes in images {
            let (w, h) = probe_header_dimensions(bytes)?;
            let pixels = u64::from(w).saturating_mul(u64::from(h));
            if pixels > self.max_pixels {
                return Err(crate::vision::validate::image_processing_error(
                    "image exceeds the pixel budget",
                ));
            }
            total_pixels = total_pixels.checked_add(pixels).ok_or_else(|| {
                crate::vision::validate::image_processing_error(
                    "total image pixel area exceeds the pixel budget",
                )
            })?;
            if total_pixels > self.max_total_pixels {
                return Err(crate::vision::validate::image_processing_error(
                    "total image pixel area exceeds the pixel budget",
                ));
            }
            dims.push((w, h));
        }
        Ok(dims)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn validate(&self, images: &[Vec<u8>]) -> Result<()> {
        self.validate_dimensions(images).map(|_| ())
    }
}

/// Exact, non-mutating prompt planning for Qwen NAPI wrappers. Copy inputs
/// before entering the worker so no JS backing-store references cross threads.
pub async fn expanded_prompt_token_count(
    image_processor: Option<Arc<QwenImageProcessor>>,
    spatial_merge_size: i32,
    prompt_tokens: Uint32Array,
    messages: Vec<ChatMessage>,
    limits: Option<ImageLimits>,
) -> Result<u32> {
    let tokens = prompt_tokens.to_vec();
    if let Some(limits) = limits {
        limits.validate_message_byte_budget(&messages)?;
    }
    let images = extract_images_from_messages(&messages);
    if images.is_empty() {
        return u32::try_from(tokens.len())
            .map_err(|_| Error::from_reason("rendered prompt token count exceeds u32"));
    }
    let image_processor = image_processor.ok_or_else(|| {
        Error::from_reason("cannot plan expanded image tokens: Qwen image processor is not loaded")
    })?;

    napi::bindgen_prelude::spawn_blocking(move || {
        let prompt_len = if let Some(limits) = limits {
            let dims = limits.validate_dimensions(&images)?;
            let (_, counts) = image_processor
                .plan_grids_and_token_counts_from_dimensions(&dims, spatial_merge_size)?;
            expanded_image_prompt_len(&tokens, &counts)?
        } else {
            plan_expanded_image_prompt_len(&image_processor, spatial_merge_size, &tokens, &images)?
        };
        u32::try_from(prompt_len)
            .map_err(|_| Error::from_reason("expanded prompt token count exceeds u32"))
    })
    .await
    .map_err(|join_error| {
        Error::new(
            Status::GenericFailure,
            format!("Expanded prompt planning worker failed: {join_error}"),
        )
    })?
}
