//! Bidirectional banded attention with per-head sinks — reference implementation.
//!
//! This is the **correctness oracle** for the fused Metal kernel. It composes
//! existing MLX ops (matmul, softmax, mask construction, concat, slice) instead
//! of running a single fused kernel, so it is intentionally slow but provably
//! correct.
//!
//! Architectural note: the kernel-backed primitive lives in `mlx-paged-attn`,
//! but adding `mlx-core` as a dependency there would create a cycle
//! (`mlx-core → mlx-paged-attn` already exists). We therefore keep this
//! reference alongside `attention.rs` in `mlx-core`.
//!
//! ## Math
//!
//! For query position `q` and key index `k`:
//!
//!   mask(q, k) = 0       if `|q - k| <= band`
//!              = -inf    otherwise
//!
//! The softmax denominator runs over the in-band keys **plus one virtual
//! per-head "sink" entry** with logit `sinks[h]`. The sink contributes to the
//! denominator but its V-projection is implicitly zero, so it shrinks the
//! attention mass routed to real tokens without contributing any value.
//!
//! ## Implementation outline (no manual loops)
//!
//! 1. `logits = (Q @ K^T) * scale`                              → `[B,H,T,T]`
//! 2. additive `[T,T]` band mask (broadcast to `[1,1,T,T]`)
//! 3. concat `sinks` as a `[B,H,T,1]` virtual column            → `[B,H,T,T+1]`
//! 4. softmax over last axis (sink mass is lost to real tokens)
//! 5. slice off the sink column                                 → `[B,H,T,T]`
//! 6. `out = attn @ V`                                          → `[B,H,T,D]`
//!
//! ## GQA
//!
//! When `num_q_heads != num_kv_heads`, K and V are repeat-interleaved along the
//! head axis by `group_size = num_q_heads / num_kv_heads`. This mirrors what
//! the eventual fused kernel will do internally.

use super::{DType, MxArray, scaled_dot_product_attention};
use napi::bindgen_prelude::*;

/// Build the `[T, T]` band mask with `0` inside the band and `-inf` outside.
///
/// Constructed as: `where(|q - k| <= band, 0, -inf)`. The caller is expected to
/// reshape to `[1, 1, T, T]` and add to the (B, H, T, T) logits tensor.
///
/// `pub(crate)` because callers that run several layers sharing the same
/// `(T, band)` pair (e.g. `privacy_filter::forward_logits`, which alternates
/// between only 2 distinct bands across its transformer stack) build this
/// once and reuse it across every such layer via [`banded_attention`],
/// instead of paying the `arange`/`sub`/`abs`/`less_equal`/`where_` chain
/// again on every layer.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn build_band_mask(t: i64, band: i32) -> Result<MxArray> {
    build_band_mask_inner(t, band)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn build_band_mask(t: i64, band: i32) -> Result<MxArray> {
    build_band_mask_inner(t, band)
}

fn build_band_mask_inner(t: i64, band: i32) -> Result<MxArray> {
    if band < 0 {
        return Err(Error::from_reason(format!(
            "build_band_mask: band must be non-negative, got {band}"
        )));
    }
    if t <= 0 {
        return Err(Error::from_reason(format!(
            "build_band_mask: T must be positive, got {t}"
        )));
    }
    let band_f = band as f64;

    // positions: [T]
    let positions = MxArray::arange(0.0, t as f64, Some(1.0), Some(DType::Float32))?;

    // q_pos: [T, 1], k_pos: [1, T]
    let q_pos = positions.reshape(&[t, 1])?;
    let k_pos = positions.reshape(&[1, t])?;

    // diff = |q - k|  → [T, T]
    let diff = q_pos.sub(&k_pos)?.abs()?;

    // band_scalar broadcasts against diff.
    let band_scalar = MxArray::scalar_float(band_f)?;
    let in_band = diff.less_equal(&band_scalar)?;

    let zero = MxArray::scalar_float(0.0)?;
    let neg_inf = MxArray::scalar_float(f64::NEG_INFINITY)?;

    // where(in_band, 0, -inf)  → [T, T] f32
    in_band.where_(&zero, &neg_inf)
}

/// Build the `[H_q, T, T+1]` augmented mask used by `banded_attention`.
///
/// Layout:
/// - `mask[h, q, k] = 0`         if `k < T && band_mask[q, k] == 0` (in-band)
/// - `mask[h, q, k] = -inf`      if `k < T && band_mask[q, k] == -inf` (out-of-band)
/// - `mask[h, q, T] = sinks[h]`  for the appended virtual sink column
///
/// `band_mask` is the `[T, T]` band-only mask (see [`build_band_mask`]) —
/// the caller supplies it rather than have this function rebuild it, so a
/// stack of layers sharing the same `(T, band)` pair only pays for the
/// `arange`/`sub`/`abs`/`less_equal`/`where_` chain once.
///
/// `out_dtype` is the dtype the mask is cast to — must match the SDPA output
/// dtype (`final_type` in MLX), otherwise SDPA rejects it because f32 does not
/// promote to bf16/f16.
fn build_band_plus_sink_mask(
    band_mask: &MxArray,
    sinks: &MxArray,
    h_q: i64,
    out_dtype: DType,
) -> Result<MxArray> {
    let band_mask_shape = band_mask.shape()?;
    let band_mask_shape = band_mask_shape.as_ref();
    if band_mask_shape.len() != 2 || band_mask_shape[0] != band_mask_shape[1] {
        return Err(Error::from_reason(format!(
            "build_band_plus_sink_mask: band_mask must be square [T, T], got {band_mask_shape:?}"
        )));
    }
    let t = band_mask_shape[0];

    // Broadcast to [H_q, T, T]. The band mask doesn't depend on the head index,
    // but the final mask does (sink column varies per head), so we materialise
    // a per-head copy via broadcast_to.
    let band_mask_per_head = band_mask.reshape(&[1, t, t])?.broadcast_to(&[h_q, t, t])?;

    // Sink column: sinks[h] → [H_q, T, 1] (broadcast over T).
    let sinks_col = sinks
        .reshape(&[h_q, 1, 1])?
        .astype(DType::Float32)?
        .broadcast_to(&[h_q, t, 1])?;

    // Concatenate along the last axis → [H_q, T, T+1] in f32.
    let mask_f32 = MxArray::concatenate(&band_mask_per_head, &sinks_col, -1)?;

    // Cast to the SDPA output dtype. MLX requires that the mask dtype promotes
    // to the output dtype; bf16/f16 don't accept an f32 mask.
    mask_f32.astype(out_dtype)
}

/// Bidirectional banded attention with per-head sinks — fast path.
///
/// Implemented by augmenting K and V with a zero "sink slot" and encoding the
/// sink logits in the mask, then calling MLX's fused
/// `scaled_dot_product_attention` (Apple's optimised Metal SDPA kernel).
///
/// Correctness sketch:
/// - Append a zero column to K → K_aug `[B, H_kv, T+1, D]`, same for V.
/// - Build a `[H_q, T, T+1]` mask where the last column carries `sinks[h]` and
///   the first T columns carry the band mask (0 in-band, -inf out-of-band).
/// - The fused kernel computes `softmax((Q @ K_aug^T) * scale + mask) @ V_aug`.
///   Because `V_aug[:, :, T, :] = 0`, the sink slot contributes nothing to the
///   numerator while still showing up in the softmax denominator — exactly the
///   sink semantics encoded in `banded_attention_reference`.
///
/// Equivalent (up to bf16/f16 rounding) to `banded_attention_reference`, but
/// substantially faster because softmax + (Q@K^T) + (attn@V) fuse into one
/// Metal shader invocation.
///
/// Shapes (same as `banded_attention_reference`):
/// - `q`:  `[B, num_q_heads, T, head_dim]`
/// - `k`:  `[B, num_kv_heads, T, head_dim]`
/// - `v`:  `[B, num_kv_heads, T, head_dim]`
/// - `sinks`: `[num_q_heads]`
/// - `band_mask`: `[T, T]` f32, `0` where `|q_pos - k_pos| <= band` else
///   `-inf` (see [`build_band_mask`]). Callers running several layers that
///   share the same `(T, band)` pair should build this once and reuse it
///   across every such call instead of passing a raw `band: i32` and
///   rebuilding the mask from scratch on every layer.
/// - returns `[B, num_q_heads, T, head_dim]`
pub fn banded_attention(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    sinks: &MxArray,
    band_mask: &MxArray,
) -> Result<MxArray> {
    if q.ndim()? != 4 || k.ndim()? != 4 || v.ndim()? != 4 {
        return Err(Error::from_reason(
            "banded_attention: Q, K, V must be 4D [B, H, T, D]",
        ));
    }
    if sinks.ndim()? != 1 {
        return Err(Error::from_reason(
            "banded_attention: sinks must be 1D [num_q_heads]",
        ));
    }

    let q_shape = q.shape()?;
    let k_shape = k.shape()?;
    let v_shape = v.shape()?;
    let sinks_shape = sinks.shape()?;
    let q_shape = q_shape.as_ref();
    let k_shape = k_shape.as_ref();
    let v_shape = v_shape.as_ref();
    let sinks_shape = sinks_shape.as_ref();

    let b = q_shape[0];
    let h_q = q_shape[1];
    let t_q = q_shape[2];
    let d = q_shape[3];

    let h_kv = k_shape[1];
    let t_kv = k_shape[2];

    if k_shape[0] != b || v_shape[0] != b {
        return Err(Error::from_reason(
            "banded_attention: batch dim must match between Q, K, V",
        ));
    }
    if k_shape[1] != h_kv || v_shape[1] != h_kv {
        return Err(Error::from_reason(
            "banded_attention: num_kv_heads must match between K and V",
        ));
    }
    if k_shape[2] != t_kv || v_shape[2] != t_kv {
        return Err(Error::from_reason(
            "banded_attention: sequence length must match between K and V",
        ));
    }
    if t_q != t_kv {
        return Err(Error::from_reason(format!(
            "banded_attention: Q/K sequence lengths must match (self-attn), got T_q={t_q}, T_kv={t_kv}"
        )));
    }
    if k_shape[3] != d || v_shape[3] != d {
        return Err(Error::from_reason(
            "banded_attention: head_dim must match between Q, K, V",
        ));
    }
    if h_q % h_kv != 0 {
        return Err(Error::from_reason(format!(
            "banded_attention: num_q_heads ({h_q}) must be a multiple of num_kv_heads ({h_kv})"
        )));
    }
    if sinks_shape[0] != h_q {
        return Err(Error::from_reason(format!(
            "banded_attention: sinks length ({}) must equal num_q_heads ({h_q})",
            sinks_shape[0]
        )));
    }

    let t = t_q;
    let dtype = q.dtype()?;

    // `band_mask` is caller-supplied (built once via `build_band_mask` and
    // reused across every layer that shares the same `(T, band)` pair — see
    // `privacy_filter::forward_logits`), so validate its shape against this
    // call's Q/K sequence length instead of trusting the caller blindly.
    let band_mask_shape = band_mask.shape()?;
    let band_mask_shape = band_mask_shape.as_ref();
    if band_mask_shape.len() != 2 || band_mask_shape[0] != t || band_mask_shape[1] != t {
        return Err(Error::from_reason(format!(
            "banded_attention: band_mask must be [T, T] with T={t}, got {band_mask_shape:?}"
        )));
    }

    // K_aug = concat([K, zeros[B, H_kv, 1, D]], axis=-2)  → [B, H_kv, T+1, D]
    // V_aug = concat([V, zeros[B, H_kv, 1, D]], axis=-2)  → [B, H_kv, T+1, D]
    //
    // V_aug's sink slot is zero so even though softmax weight may be non-zero
    // for the sink column, the resulting V contribution is zero — only the
    // denominator share matters.
    let pad_shape = [b, h_kv, 1, d];
    let pad_k = MxArray::zeros(&pad_shape, Some(dtype))?;
    let pad_v = MxArray::zeros(&pad_shape, Some(dtype))?;
    let k_aug = MxArray::concatenate(k, &pad_k, -2)?;
    let v_aug = MxArray::concatenate(v, &pad_v, -2)?;

    // Build [H_q, T, T+1] mask, cast to the SDPA output dtype (= q's dtype).
    let mask = build_band_plus_sink_mask(band_mask, sinks, h_q, dtype)?;

    let scale = 1.0 / (d as f64).sqrt();
    scaled_dot_product_attention(q, &k_aug, &v_aug, scale, Some(&mask))
}
