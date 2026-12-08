//! Lossless repack of Google "gemma-QAT" per-output-channel **symmetric**
//! packed weights into MLX group-wise **affine** quantized form.
//!
//! ## Scope
//!
//! This helper handles tensors with **one scale per output row**: linear
//! projections, `lm_head`, and the vocabulary `embed_tokens` embedding.
//! `weight_scale` has shape `[out, 1]` (one f32 per output row, no zero-point).
//! Dequant is `w = q_signed * weight_scale[row]`.
//!
//! Tensors with **per-group** scales — such as the per-layer embedding
//! `embed_tokens_per_layer` whose scale shape is `[vocab, num_groups]` (one
//! scale per 256-element block) — are NOT in scope for this helper and are
//! handled by a separate conversion path.
//!
//! ## Mapping onto MLX affine
//!
//! The unsigned stored value (the raw nibble/crumb, BEFORE subtracting the
//! symmetric offset 2^(bits-1)) is exactly MLX's `q_unsigned ∈ [0, 2^bits-1]`.
//! So the per-output-channel symmetric form maps losslessly onto MLX affine:
//!
//! ```text
//! MLX affine:  w[o, c] = q_unsigned[o,c] * scales[o,g] + biases[o,g]   (g = c / group_size)
//! Google:      w[o, c] = (q_unsigned[o,c] - 2^(bits-1)) * weight_scale[o]
//! ⇒
//!   pack the RAW nibble/crumb (no subtraction) into MLX uint32 layout
//!   scales[o, g] = weight_scale[o]                    (broadcast per-row scale to every group)
//!   biases[o, g] = -(2^(bits-1)) * weight_scale[o]    (constant per row)
//! ```
//!
//! This mirrors the GGUF Q4_0 → MLX affine repack in [`super::gguf`], which
//! packs 8×4-bit per u32 little-endian with `bias = -8 * scale`. Here the
//! bit-width and packed-input order are generalized to Google's 2/4-bit layout
//! (low bits first along the input dim).

/// Lossless repack of Google gemma-QAT per-output-channel symmetric weights
/// (2 or 4 bit) into MLX group-wise affine form.
///
/// # Arguments
/// * `packed` — row-major `[out, in/(8/bits)]` Google `.weight` bytes
/// * `weight_scale` — per-row scale, length == `out_features`
/// * `out_features` — number of output channels (rows)
/// * `in_features` — number of input channels (logical columns per row)
/// * `bits` — 2 or 4
/// * `group_size` — MLX affine group size (e.g. 128 for linear projections;
///   MLX affine only accepts 32/64/128, and since every group in a row
///   carries the same source per-row scale, 128 is always optimal here)
///
/// # Returns
/// `(weight, scales, biases)` as raw Vecs:
/// * `weight` — uint32, row-major `[out, in*bits/32]`
/// * `scales` — f32, row-major `[out, in/group_size]`
/// * `biases` — f32, row-major `[out, in/group_size]`
///
/// # Panics
/// Panics if the inputs are inconsistent (wrong `bits`, mismatched lengths, or
/// dimensions that are not divisible by the packing/group constraints). These
/// are programmer errors in the caller (the converter), not runtime data.
pub fn repack_symmetric_to_mlx_affine(
    packed: &[u8],
    weight_scale: &[f32],
    out_features: usize,
    in_features: usize,
    bits: u32,
    group_size: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    assert!(bits == 2 || bits == 4, "bits must be 2 or 4, got {bits}");
    assert_eq!(
        weight_scale.len(),
        out_features,
        "weight_scale length must equal out_features"
    );

    let values_per_byte = 8 / bits as usize; // 4-bit → 2, 2-bit → 4
    let values_per_u32 = 32 / bits as usize; // 4-bit → 8, 2-bit → 16

    assert_eq!(
        in_features % values_per_byte,
        0,
        "in_features ({in_features}) must be divisible by values_per_byte ({values_per_byte})"
    );
    assert_eq!(
        in_features % values_per_u32,
        0,
        "in_features ({in_features}) must be divisible by values_per_u32 ({values_per_u32})"
    );
    assert_eq!(
        in_features % group_size,
        0,
        "in_features ({in_features}) must be divisible by group_size ({group_size})"
    );

    let bytes_per_row = in_features / values_per_byte;
    assert_eq!(
        packed.len(),
        out_features * bytes_per_row,
        "packed length ({}) must equal out_features * bytes_per_row ({})",
        packed.len(),
        out_features * bytes_per_row
    );

    let u32_per_row = in_features * bits as usize / 32;
    let groups_per_row = in_features / group_size;
    // Symmetric offset folded entirely into the affine bias.
    let zero_point = (1u32 << (bits - 1)) as f32; // 8 @ 4-bit, 2 @ 2-bit
    let nibble_mask: u32 = (1u32 << bits) - 1; // 0xF @ 4-bit, 0x3 @ 2-bit

    let mut weight = vec![0u32; out_features * u32_per_row];
    let mut scales = vec![0f32; out_features * groups_per_row];
    let mut biases = vec![0f32; out_features * groups_per_row];

    for o in 0..out_features {
        let s = weight_scale[o];
        let bias = -zero_point * s;
        for g in 0..groups_per_row {
            scales[o * groups_per_row + g] = s;
            biases[o * groups_per_row + g] = bias;
        }

        let row_bytes = &packed[o * bytes_per_row..(o + 1) * bytes_per_row];
        let row_out = &mut weight[o * u32_per_row..(o + 1) * u32_per_row];

        // Walk the logical input dim in order, emitting the RAW unsigned
        // nibble/crumb (low bits first within each byte, matching Google's
        // unpack order), and pack `values_per_u32` of them little-endian into
        // each u32 word (value j in bits [bits*j .. bits*j+bits-1]).
        for col in 0..in_features {
            let byte = row_bytes[col / values_per_byte];
            let slot_in_byte = col % values_per_byte;
            let q_unsigned = (u32::from(byte) >> (slot_in_byte * bits as usize)) & nibble_mask;

            let word = col / values_per_u32;
            let slot_in_word = col % values_per_u32;
            row_out[word] |= q_unsigned << (slot_in_word * bits as usize);
        }
    }

    (weight, scales, biases)
}

/// Lossless repack of Google gemma-QAT **per-group** symmetric weights into MLX
/// group-wise affine form, replicating each source group's scale across the
/// `src_group_size / dst_group_size` MLX sub-groups it spans.
///
/// This is the per-group sibling of [`repack_symmetric_to_mlx_affine`]. It exists
/// for the per-layer embedding `embed_tokens_per_layer`, whose `embedding_scale`
/// has shape `[rows, num_src_groups]` (one f32 per `src_group_size`-wide block of
/// the logical input dim) rather than one scale per row. MLX affine only accepts
/// `group_size ∈ {32, 64, 128}`, so a 256-wide source group is emitted as two
/// adjacent 128-wide MLX groups carrying the same (constant-within-the-block)
/// scale — lossless.
///
/// # Arguments
/// * `packed` — row-major `[rows, in/(8/bits)]` Google packed bytes
/// * `group_scale` — row-major `[rows, num_src_groups]` per-source-group scale
/// * `rows` — number of output rows (vocab entries for the PLE embedding)
/// * `in_features` — logical input channels per row
/// * `bits` — 2 or 4
/// * `src_group_size` — width of a source scale block (e.g. 256)
/// * `dst_group_size` — MLX affine group size (e.g. 128); must divide `src_group_size`
///
/// # Returns
/// `(weight, scales, biases)` as raw Vecs:
/// * `weight` — uint32, row-major `[rows, in*bits/32]`
/// * `scales` — f32, row-major `[rows, in/dst_group_size]`
/// * `biases` — f32, row-major `[rows, in/dst_group_size]`
///
/// # Panics
/// Panics on inconsistent inputs (wrong `bits`, mismatched lengths, or dimensions
/// that violate the packing / group constraints). These are programmer errors in
/// the caller (the converter), not runtime data.
pub fn repack_symmetric_per_group_to_mlx_affine(
    packed: &[u8],
    group_scale: &[f32],
    rows: usize,
    in_features: usize,
    bits: u32,
    src_group_size: usize,
    dst_group_size: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    assert!(bits == 2 || bits == 4, "bits must be 2 or 4, got {bits}");
    assert!(dst_group_size > 0, "dst_group_size must be > 0");
    assert_eq!(
        src_group_size % dst_group_size,
        0,
        "src_group_size ({src_group_size}) must be divisible by dst_group_size ({dst_group_size})"
    );

    let values_per_byte = 8 / bits as usize; // 4-bit → 2, 2-bit → 4
    let values_per_u32 = 32 / bits as usize; // 4-bit → 8, 2-bit → 16

    assert_eq!(
        in_features % values_per_byte,
        0,
        "in_features ({in_features}) must be divisible by values_per_byte ({values_per_byte})"
    );
    assert_eq!(
        in_features % values_per_u32,
        0,
        "in_features ({in_features}) must be divisible by values_per_u32 ({values_per_u32})"
    );
    assert_eq!(
        in_features % src_group_size,
        0,
        "in_features ({in_features}) must be divisible by src_group_size ({src_group_size})"
    );
    assert_eq!(
        in_features % dst_group_size,
        0,
        "in_features ({in_features}) must be divisible by dst_group_size ({dst_group_size})"
    );

    let num_src_groups = in_features / src_group_size;
    assert_eq!(
        group_scale.len(),
        rows * num_src_groups,
        "group_scale length ({}) must equal rows * num_src_groups ({})",
        group_scale.len(),
        rows * num_src_groups
    );

    let bytes_per_row = in_features / values_per_byte;
    assert_eq!(
        packed.len(),
        rows * bytes_per_row,
        "packed length ({}) must equal rows * bytes_per_row ({})",
        packed.len(),
        rows * bytes_per_row
    );

    let u32_per_row = in_features * bits as usize / 32;
    let dst_groups_per_row = in_features / dst_group_size;
    let sub_per_src = src_group_size / dst_group_size; // 256/128 = 2
    let zero_point = (1u32 << (bits - 1)) as f32; // 8 @ 4-bit, 2 @ 2-bit
    let nibble_mask: u32 = (1u32 << bits) - 1;

    let mut weight = vec![0u32; rows * u32_per_row];
    let mut scales = vec![0f32; rows * dst_groups_per_row];
    let mut biases = vec![0f32; rows * dst_groups_per_row];

    for o in 0..rows {
        // Replicate each source-group scale across the dst sub-groups it spans.
        for dg in 0..dst_groups_per_row {
            let src_g = dg / sub_per_src;
            let s = group_scale[o * num_src_groups + src_g];
            scales[o * dst_groups_per_row + dg] = s;
            biases[o * dst_groups_per_row + dg] = -zero_point * s;
        }

        let row_bytes = &packed[o * bytes_per_row..(o + 1) * bytes_per_row];
        let row_out = &mut weight[o * u32_per_row..(o + 1) * u32_per_row];

        for col in 0..in_features {
            let byte = row_bytes[col / values_per_byte];
            let slot_in_byte = col % values_per_byte;
            let q_unsigned = (u32::from(byte) >> (slot_in_byte * bits as usize)) & nibble_mask;

            let word = col / values_per_u32;
            let slot_in_word = col % values_per_u32;
            row_out[word] |= q_unsigned << (slot_in_word * bits as usize);
        }
    }

    (weight, scales, biases)
}
