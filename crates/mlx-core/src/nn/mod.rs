use crate::array::MxArray;
use napi::bindgen_prelude::*;

// Module declarations
pub mod activations;
pub mod causal_conv;
pub mod conv1d;
pub mod conv3d;
pub mod conv_transpose1d;
pub mod embedding;
pub mod linear;
pub mod losses;
pub mod normalization;
pub mod rope;
pub mod rope_scaling;

// Re-export all public items
pub use activations::Activations;
pub use conv1d::Conv1d;
pub use conv3d::{Conv3d, conv3d};
pub use embedding::Embedding;
pub(crate) use embedding::EmbeddingRawView;
pub use linear::Linear;
pub use losses::Losses;
pub use normalization::{
    GroupedRMSNorm, LayerNorm, RMSNorm, RMSNormGated, layer_norm_no_affine, rms_norm_scaled,
    rms_norm_unscaled,
};
pub use rope::RoPE;

/// Compute logsumexp in chunks along the vocabulary dimension.
///
/// For large vocabularies (>65536 tokens), splits computation into chunks
/// and reduces using the logsumexp identity:
/// logsumexp([a,b,c]) = logsumexp([logsumexp(a), logsumexp(b), logsumexp(c)])
///
/// This enables memory-efficient cross-entropy computation for models with
/// large vocabularies like Qwen3 (151,936 tokens) by avoiding materializing
/// the full [batch, seq_len, vocab_size] tensor during logsumexp.
///
/// # Arguments
/// * `logits` - Tensor of shape [batch, seq_len, vocab_size] or any shape
/// * `chunk_size` - Maximum chunk size (default 65536)
/// * `axis` - Axis to reduce (default -1 for last/vocab dimension)
/// * `keepdims` - Whether to keep the reduced dimension (default true)
///
/// # Returns
/// * logsumexp result with the specified axis reduced
///
/// # Example
/// ```ignore
/// let logits = MxArray::random_normal(&[8, 256, 151936], 0.0, 1.0, None)?;
/// let standard = logits.logsumexp(Some(&[-1]), Some(true))?;
/// let chunked = chunked_logsumexp(&logits, Some(65536), Some(-1), Some(true))?;
/// // standard and chunked should be equal within floating point tolerance
/// ```
pub fn chunked_logsumexp(
    logits: &MxArray,
    chunk_size: Option<i64>,
    axis: Option<i32>,
    keepdims: Option<bool>,
) -> Result<MxArray> {
    let chunk_size = chunk_size.unwrap_or(65536);
    let axis_raw = axis.unwrap_or(-1);
    let keepdims = keepdims.unwrap_or(true);

    let shape = logits.shape()?;
    let ndim = shape.len();

    if ndim == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "chunked_logsumexp requires at least 1D input",
        ));
    }

    // Normalize axis to positive index
    let axis_normalized = if axis_raw < 0 {
        (ndim as i32 + axis_raw) as usize
    } else {
        axis_raw as usize
    };

    if axis_normalized >= ndim {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "axis {} out of bounds for tensor with {} dimensions",
                axis_raw, ndim
            ),
        ));
    }

    let dim_size = shape[axis_normalized];

    // If dimension is small enough, use standard logsumexp
    if dim_size <= chunk_size {
        return logits.logsumexp(Some(&[axis_raw]), Some(keepdims));
    }

    // Chunked path: split the dimension into chunks
    let n_chunks = (dim_size + chunk_size - 1) / chunk_size; // ceil division
    let mut chunk_logsumexps: Vec<MxArray> = Vec::with_capacity(n_chunks as usize);

    for i in 0..n_chunks {
        let start = i * chunk_size;
        let end = ((i + 1) * chunk_size).min(dim_size);

        // Slice along the target axis: logits[..., start:end, ...]
        let chunk = logits.slice_axis(axis_normalized, start, end)?;

        // Compute logsumexp for this chunk, always keeping dims for stacking
        let chunk_lse = chunk.logsumexp(Some(&[axis_raw]), Some(true))?;
        chunk_logsumexps.push(chunk_lse);
    }

    // Concatenate chunk results along the same axis
    // Each chunk_lse has shape [..., 1, ...] where 1 is at axis_normalized
    // After concat: [..., n_chunks, ...]
    let refs: Vec<&MxArray> = chunk_logsumexps.iter().collect();
    let stacked = MxArray::concatenate_many(refs, Some(axis_raw))?;

    // Final reduction: logsumexp across the chunks
    // This applies the identity: logsumexp([lse_0, lse_1, ...]) = final logsumexp
    stacked.logsumexp(Some(&[axis_raw]), Some(keepdims))
}

/// Memory-efficient selective log-softmax using logsumexp decomposition.
///
/// Instead of computing full log_softmax [B,T,V] then gathering,
/// computes logsumexp [B,T,1] + gather [B,T,1] - avoiding 99.99% memory overhead.
///
/// Mathematical identity: log_softmax(x_i) = x_i - logsumexp(x)
///
/// Memory comparison for batch=8, seq=256, vocab=151936:
/// - Standard: [B,T,V] = 1.2 GB intermediate tensor
/// - Efficient: [B,T,1] + [B,T,1] = 16 KB total
///
/// # Arguments
/// * `logits` - Model logits, shape (B, T, V) where V=vocab_size
/// * `target_ids` - Token IDs to extract probabilities for, shape (B, T)
/// * `vocab_chunk_size` - Optional chunk size for logsumexp computation (default 65536)
/// * `ignore_index` - Optional token ID to ignore (returns 0.0 for these positions).
///   Default is -100. Use `Some(i64::MIN)` to disable ignore behavior.
/// * `logit_softcapping` - Optional softcapping value (e.g., 30.0 for Gemma 2).
///   Applies logits = softcap * tanh(logits / softcap) before log-softmax.
///   This bounds logits to [-softcap, +softcap] smoothly.
///
/// # Returns
/// * Log probabilities for selected tokens, shape (B, T)
///   Positions where `target_id == ignore_index` will have log probability 0.0
pub fn efficient_selective_log_softmax(
    logits: &MxArray,
    target_ids: &MxArray,
    vocab_chunk_size: Option<i64>,
    ignore_index: Option<i64>,
    logit_softcapping: Option<f64>,
) -> Result<MxArray> {
    // Validate shapes (same as selective_log_softmax)
    let logits_shape = logits.shape()?;
    let targets_shape = target_ids.shape()?;

    if logits_shape.len() != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "logits must be 3D (B, T, V), got {} dims",
                logits_shape.len()
            ),
        ));
    }

    if targets_shape.len() != 2 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "target_ids must be 2D (B, T), got {} dims",
                targets_shape.len()
            ),
        ));
    }

    let batch_size = logits_shape[0];
    let seq_len = logits_shape[1];

    if targets_shape[0] != batch_size || targets_shape[1] != seq_len {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "Shape mismatch: logits ({}, {}), target_ids ({}, {})",
                batch_size, seq_len, targets_shape[0], targets_shape[1]
            ),
        ));
    }

    // Float32 upcast for numerical stability (matches TRL pattern)
    let mut logits_f32 = if logits.dtype()? != crate::array::DType::Float32 {
        logits.astype(crate::array::DType::Float32)?
    } else {
        logits.clone()
    };

    // Apply logit softcapping if specified (Gemma 2 style)
    // Formula: logits = softcap * tanh(logits / softcap)
    // This bounds logits to [-softcap, +softcap] smoothly
    if let Some(softcap) = logit_softcapping
        && softcap > 0.0
    {
        let scaled = logits_f32.div_scalar(softcap)?;
        let tanh_vals = scaled.tanh()?;
        logits_f32 = tanh_vals.mul_scalar(softcap)?;
    }

    // Step 1: Compute logsumexp along vocab dimension using chunking for large vocabs
    // Shape: [B, T, V] -> [B, T, 1] with keepdims=true
    // This is O(B*T*V) compute but only O(B*T) memory!
    // For large vocabularies (>65536), chunking avoids memory overhead
    let logsumexp_vals = chunked_logsumexp(&logits_f32, vocab_chunk_size, Some(-1), Some(true))?;

    // Step 2: Gather selected logits
    // Expand target_ids: [B, T] -> [B, T, 1]
    let targets_expanded = target_ids.reshape(&[batch_size, seq_len, 1])?;
    // Gather: [B, T, V] @ indices [B, T, 1] -> [B, T, 1]
    let selected_logits = logits_f32.take_along_axis(&targets_expanded, -1)?;

    // Step 3: Subtract logsumexp from selected logits
    // log_softmax(x_i) = x_i - logsumexp(x)
    let result = selected_logits.sub(&logsumexp_vals)?;

    // Step 4: Squeeze to [B, T]
    let result = result.squeeze(Some(&[2]))?;

    // Step 5: Handle ignore_index - set logprobs to 0.0 where target_id == ignore_index
    // Default ignore_index is -100 (standard PyTorch convention)
    // Use i64::MIN to disable ignore behavior entirely
    let ignore_idx = ignore_index.unwrap_or(-100);
    if ignore_idx != i64::MIN {
        // Create mask: target_ids != ignore_index (true where NOT ignored)
        // Use scalar_int to create a 0-dimensional array for broadcasting comparison
        let ignore_scalar = MxArray::scalar_int(ignore_idx as i32)?;
        let mask = target_ids.not_equal(&ignore_scalar)?;

        // Convert mask to float32 and multiply (0.0 for ignored, 1.0 otherwise)
        let mask_f32 = mask.astype(crate::array::DType::Float32)?;
        result.mul(&mask_f32)
    } else {
        Ok(result)
    }
}
