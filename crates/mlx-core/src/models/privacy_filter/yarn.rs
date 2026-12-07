//! YaRN-scaled RoPE frequencies for the OpenAI Privacy Filter.
//!
//! This is a 1:1 port of `mlx_lm.models.rope_utils.YarnRoPE` — see
//! `mlx-lm/mlx_lm/models/rope_utils.py` in the workspace. The frequencies are
//! computed once at model load and shared across all attention layers; the
//! runtime call into `mlx_fast_rope_with_freqs` consumes them directly.
//!
//! ## Math (matches mlx-lm verbatim)
//!
//! ```text
//! freq_extra[i] = theta ^ (2i / head_dim)                 // [head_dim/2]
//! freq_inter[i] = factor * freq_extra[i]
//!
//! corr_dim(num_rot) = head_dim * ln(orig_max / (num_rot * 2π)) / (2 * ln(theta))
//! low  = max(0, floor(corr_dim(beta_fast)))
//! high = min(head_dim - 1, ceil(corr_dim(beta_slow)))
//!
//! ramp(i) = clamp((i - low) / (high - low), 0, 1)         // arange over head_dim/2
//! freq_mask(i) = 1 - ramp(i)                              // 1 at high-freq end
//!
//! freqs(i) = (freq_inter[i] * freq_extra[i]) /
//!            (freq_inter[i] * freq_mask(i) + freq_extra[i] * (1 - freq_mask(i)))
//! ```
//!
//! Intuitively `_freqs[i]` is the "period" of dim `i` consumed by
//! `mlx.fast.rope` (the kernel divides position by this value when computing
//! the rotation angle, so **larger value ⇒ slower rotation ⇒ longer
//! wavelength**):
//! - High-frequency dims (small i, `freq_mask=1`) keep the un-scaled period
//!   `freq_extra[i]`. They already saturate at the original training
//!   context, so YaRN leaves them alone.
//! - Low-frequency dims (large i, `freq_mask=0`) get the period multiplied by
//!   `factor` (so the rotation slows down by `factor`×), letting them span
//!   the extrapolated context without aliasing.
//! - A linear ramp between `low` and `high` smoothly interpolates the two
//!   regimes so there's no discontinuity in the rotation rate.

use crate::array::MxArray;
use napi::bindgen_prelude::*;

use super::config::RopeParameters;

/// Compute YaRN-scaled RoPE frequencies for the given head_dim and rope params.
///
/// Returns a 1-D `MxArray` of shape `[head_dim / 2]` in `f32` — the exact
/// `freqs` argument expected by `mlx_fast_rope_with_freqs`.
///
/// # Panics
/// Does not panic. Returns an error if `head_dim` is odd or zero.
pub fn compute_yarn_freqs(head_dim: usize, params: &RopeParameters) -> Result<MxArray> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(Error::from_reason(format!(
            "compute_yarn_freqs: head_dim must be a positive even integer, got {head_dim}"
        )));
    }

    let theta = params.rope_theta;
    let factor = params.factor;
    let beta_fast = params.beta_fast;
    let beta_slow = params.beta_slow;
    let orig_max = params.original_max_position_embeddings as f32;

    if theta <= 1.0 {
        return Err(Error::from_reason(format!(
            "compute_yarn_freqs: rope_theta must be > 1.0, got {theta}"
        )));
    }
    if factor <= 0.0 {
        return Err(Error::from_reason(format!(
            "compute_yarn_freqs: factor must be > 0, got {factor}"
        )));
    }
    if orig_max <= 0.0 {
        return Err(Error::from_reason(format!(
            "compute_yarn_freqs: original_max_position_embeddings must be > 0, got {orig_max}"
        )));
    }

    let half = head_dim / 2;
    let two_pi = 2.0 * std::f32::consts::PI;
    let log_theta = theta.ln();

    // freq_extra[i] = theta ^ (2i / head_dim)
    // freq_inter[i] = factor * freq_extra[i]
    let mut freq_extra = vec![0f32; half];
    let mut freq_inter = vec![0f32; half];
    for i in 0..half {
        let exponent = 2.0 * (i as f32) / (head_dim as f32);
        let f_extra = theta.powf(exponent);
        freq_extra[i] = f_extra;
        freq_inter[i] = factor * f_extra;
    }

    // Correction range — `low` and `high` are computed in [0, head_dim-1] units
    // but the ramp is evaluated over the half-array. Matches mlx-lm's
    // `yarn_find_correction_range`.
    let corr_dim = |num_rotations: f32| -> f32 {
        head_dim as f32 * (orig_max / (num_rotations * two_pi)).ln() / (2.0 * log_theta)
    };
    let low_f = corr_dim(beta_fast).floor().max(0.0);
    let high_f = corr_dim(beta_slow).ceil().min((head_dim - 1) as f32);

    // Singularity guard (Python adds 0.001 to max when min == max).
    let range = if (high_f - low_f).abs() < f32::EPSILON {
        (high_f - low_f) + 1e-3
    } else {
        high_f - low_f
    };

    // freqs[i] = (freq_inter * freq_extra) / (freq_inter * mask + freq_extra * (1 - mask))
    // where mask = 1 - clamp((i - low) / range, 0, 1).
    let mut freqs = vec![0f32; half];
    for i in 0..half {
        let ramp = ((i as f32 - low_f) / range).clamp(0.0, 1.0);
        let freq_mask = 1.0 - ramp;
        let denom = freq_inter[i] * freq_mask + freq_extra[i] * (1.0 - freq_mask);
        freqs[i] = (freq_inter[i] * freq_extra[i]) / denom;
    }

    MxArray::from_float32(&freqs, &[half as i64])
}
