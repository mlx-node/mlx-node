// Sampling utilities for text generation
// Reference: mlx-lm/mlx_lm/sample_utils.py
//
// This module implements various sampling strategies for language model generation:
// - Temperature scaling
// - Top-k sampling
// - Top-p (nucleus) sampling
// - Min-p sampling

use crate::array::{DType, MxArray};
use crate::nn::Activations;
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use rand::{Rng, RngExt};
use std::sync::OnceLock;

#[cfg(not(feature = "test-hooks"))]
mod dense_draw;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dense_draw;
#[allow(unused_imports)]
pub(crate) use dense_draw::{
    explicit_key_array, explicit_keys_batch, materialize_draft_tokens, sample_dense_distribution,
    sample_dense_distribution_array, sample_dense_distribution_batch_array, sample_logits_with_key,
    sample_talker_logits,
};

/// Configuration for sampling strategies
/// ⚡ PERFORMANCE: Made Copy to avoid cloning on every token
#[napi(object)]
#[derive(Clone, Copy)]
pub struct SamplingConfig {
    /// Temperature for softmax (default: 1.0). Lower = more deterministic
    pub temperature: Option<f64>,
    /// Number of top tokens to keep (top-k sampling). 0 = disabled
    pub top_k: Option<i32>,
    /// Cumulative probability threshold (top-p/nucleus sampling). 1.0 = disabled
    pub top_p: Option<f64>,
    /// Minimum probability threshold relative to max (min-p sampling). 0 = disabled
    pub min_p: Option<f64>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: Some(1.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        }
    }
}

const SPARSE_DISTRIBUTION_MAX_TOP_K: i32 = 256;

/// f32 epsilon at or below which a `temperature` selects the greedy (argmax)
/// sampler path. MUST equal the C++ `GREEDY_TEMPERATURE_EPS` (`1e-6f`) in
/// `crates/mlx-sys/src/mlx_misc_ops.cpp`.
pub(crate) const GREEDY_TEMPERATURE_EPS: f32 = 1e-6;

/// Whether `temperature` selects the greedy (argmax) sampler path.
///
/// CRITICAL — this MUST reproduce the C++ greedy guard BIT-FOR-BIT. The
/// sampler FFIs (`mlx_compiled_sample_full`, `mlx_compiled_sampling_distribution`,
/// `mlx_compiled_sample_and_logprobs`) take `temperature` as `f32`, and C++
/// compares `(f32)temperature <= GREEDY_TEMPERATURE_EPS` (`1e-6f`). If the Rust
/// accept/sparse gates compared the *f64* temperature against an f64 `1e-6`
/// instead, a value in the narrow window `(1e-6_f64, 1e-6f-as-real ≈ 1.0000000117e-6]`
/// would be stochastic to Rust but greedy to C++ — reintroducing the
/// draw-vs-accept distribution mismatch the q/p (proposal/target) path exists to
/// prevent. Casting to f32 BEFORE the comparison reproduces the C++ decision
/// exactly (same IEEE round-to-nearest cast, same `1e-6f` threshold bit pattern,
/// same `<=`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn is_greedy_temperature(temperature: f64) -> bool {
    (temperature as f32) <= GREEDY_TEMPERATURE_EPS
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn is_greedy_temperature(temperature: f64) -> bool {
    (temperature as f32) <= GREEDY_TEMPERATURE_EPS
}

mod parity_mode {
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum SamplerParityMode {
        Current,
        Mtplx,
    }

    impl SamplerParityMode {
        pub(super) fn ffi_code(self) -> i32 {
            match self {
                Self::Current => 0,
                Self::Mtplx => 1,
            }
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
use parity_mode::SamplerParityMode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use parity_mode::SamplerParityMode;

#[cfg(not(feature = "test-hooks"))]
fn sampler_parity_mode() -> SamplerParityMode {
    sampler_parity_mode_impl()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sampler_parity_mode() -> SamplerParityMode {
    sampler_parity_mode_impl()
}

fn sampler_parity_mode_impl() -> SamplerParityMode {
    static CACHE: OnceLock<SamplerParityMode> = OnceLock::new();
    *CACHE.get_or_init(|| {
        let raw = std::env::var("MLX_MTP_SAMPLER_PARITY").unwrap_or_default();
        match raw.trim().to_ascii_lowercase().as_str() {
            "mtplx" | "mlx-lm" | "mlx_lm" | "temperature-first" | "temperature_first" => {
                SamplerParityMode::Mtplx
            }
            _ => SamplerParityMode::Current,
        }
    })
}

/// Whether the sampler filters in mlx-node's own order (top_k, top_p, min_p
/// on the temperature-1 distribution), not the MTPLX parity order.
pub(crate) fn default_filter_order() -> bool {
    sampler_parity_mode() == SamplerParityMode::Current
}

/// Owned sparse probability distribution used by stochastic MTP acceptance.
///
/// The support is intentionally tiny (`top_k`, typically 20), so linear scans
/// are faster and simpler than allocating a hash table per draft position.
#[derive(Clone, Debug)]
pub struct SparseDistribution {
    token_ids: Vec<i32>,
    probs: Vec<f64>,
    vocab_size: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SparseDistributionRef<'a> {
    token_ids: &'a [i32],
    probs: &'a [f64],
    vocab_size: usize,
}

mod sparse_rows {
    use napi::bindgen_prelude::*;

    use super::{SparseDistribution, SparseDistributionRef};

    #[derive(Clone, Debug)]
    pub struct SparseDistributionRows {
        pub(super) token_ids: Vec<i32>,
        pub(super) probs: Vec<f64>,
        pub(super) rows: usize,
        pub(super) width: usize,
        pub(super) vocab_size: usize,
    }

    impl SparseDistributionRows {
        pub fn row(&self, row: usize) -> Result<SparseDistributionRef<'_>> {
            if row >= self.rows {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "sparse distribution row {} out of bounds for {} rows",
                        row, self.rows
                    ),
                ));
            }
            let start = row * self.width;
            let end = start + self.width;
            Ok(SparseDistributionRef {
                token_ids: &self.token_ids[start..end],
                probs: &self.probs[start..end],
                vocab_size: self.vocab_size,
            })
        }

        pub fn row_owned(&self, row: usize) -> Result<SparseDistribution> {
            let row_ref = self.row(row)?;
            Ok(SparseDistribution {
                token_ids: row_ref.token_ids.to_vec(),
                probs: row_ref.probs.to_vec(),
                vocab_size: row_ref.vocab_size,
            })
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use sparse_rows::SparseDistributionRows;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use sparse_rows::SparseDistributionRows;

impl SparseDistribution {
    pub fn from_parts(token_ids: Vec<i32>, mut probs: Vec<f64>, vocab_size: usize) -> Result<Self> {
        if token_ids.is_empty() || token_ids.len() != probs.len() || vocab_size == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "invalid sparse distribution: ids={} probs={} vocab={vocab_size}",
                    token_ids.len(),
                    probs.len()
                ),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(token_ids.len());
        let mut total = 0.0f64;
        for (&token_id, &prob) in token_ids.iter().zip(probs.iter()) {
            if token_id < 0 || token_id as usize >= vocab_size || !seen.insert(token_id) {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "invalid sparse distribution token id {token_id} for vocab {vocab_size}"
                    ),
                ));
            }
            if !prob.is_finite() || prob < 0.0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("invalid sparse distribution probability {prob}"),
                ));
            }
            total += prob;
        }
        if !total.is_finite() || total <= 0.0 {
            return Err(Error::new(
                Status::InvalidArg,
                "sparse distribution has no positive probability mass".to_string(),
            ));
        }
        for prob in &mut probs {
            *prob /= total;
        }
        Ok(Self {
            token_ids,
            probs,
            vocab_size,
        })
    }

    pub fn as_row(&self) -> SparseDistributionRef<'_> {
        SparseDistributionRef {
            token_ids: &self.token_ids,
            probs: &self.probs,
            vocab_size: self.vocab_size,
        }
    }

    /// The candidates and their probabilities, in the order lookups scan them.
    pub fn candidates(&self) -> (&[i32], &[f64]) {
        (&self.token_ids, &self.probs)
    }
}

impl SparseDistributionRef<'_> {
    pub fn probability(&self, token_id: i32) -> f64 {
        self.token_ids
            .iter()
            .zip(self.probs.iter())
            .find_map(|(&id, &prob)| {
                if id == token_id && prob > 0.0 {
                    Some(prob)
                } else {
                    None
                }
            })
            .unwrap_or(0.0)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn positive_rank(&self, token_id: i32) -> Option<usize> {
        self.positive_rank_impl(token_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn positive_rank(&self, token_id: i32) -> Option<usize> {
        self.positive_rank_impl(token_id)
    }

    fn positive_rank_impl(&self, token_id: i32) -> Option<usize> {
        let mut rank = 0usize;
        for (&id, &prob) in self.token_ids.iter().zip(self.probs.iter()) {
            if !prob.is_finite() || prob <= 0.0 {
                continue;
            }
            rank += 1;
            if id == token_id {
                return Some(rank);
            }
        }
        None
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn top_entry(&self) -> Option<(i32, f64)> {
        self.top_entry_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn top_entry(&self) -> Option<(i32, f64)> {
        self.top_entry_impl()
    }

    fn top_entry_impl(&self) -> Option<(i32, f64)> {
        let mut best: Option<(i32, f64)> = None;
        for (&id, &prob) in self.token_ids.iter().zip(self.probs.iter()) {
            if !prob.is_finite() || prob <= 0.0 {
                continue;
            }
            match best {
                Some((_, best_prob)) if prob <= best_prob => {}
                _ => best = Some((id, prob)),
            }
        }
        best
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Result<i32> {
        sample_sparse_slices(self.token_ids, self.probs, rng)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Result<i32> {
        sample_sparse_slices(self.token_ids, self.probs, rng)
    }
}

fn sample_sparse_slices<R: Rng + ?Sized>(
    token_ids: &[i32],
    probs: &[f64],
    rng: &mut R,
) -> Result<i32> {
    if token_ids.len() != probs.len() || token_ids.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "sparse distribution token/probability shape mismatch".to_string(),
        ));
    }

    let total: f64 = probs
        .iter()
        .copied()
        .filter(|p| p.is_finite() && *p > 0.0)
        .sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            "sparse distribution has no positive probability mass".to_string(),
        ));
    }

    let u: f64 = rng.random::<f64>() * total;
    let mut cumulative = 0.0f64;
    let mut last_positive: Option<i32> = None;
    for (&token_id, &prob) in token_ids.iter().zip(probs.iter()) {
        if !prob.is_finite() || prob <= 0.0 {
            continue;
        }
        cumulative += prob;
        last_positive = Some(token_id);
        if u < cumulative {
            return Ok(token_id);
        }
    }

    last_positive.ok_or_else(|| {
        Error::new(
            Status::InvalidArg,
            "sparse distribution has no sampleable token".to_string(),
        )
    })
}

pub(crate) fn sparse_distribution_supported(config: &SamplingConfig) -> bool {
    let temperature = config.temperature.unwrap_or(1.0);
    let top_k = config.top_k.unwrap_or(0);
    let min_p = config.min_p.unwrap_or(0.0);
    !is_greedy_temperature(temperature)
        && top_k > 0
        && top_k <= SPARSE_DISTRIBUTION_MAX_TOP_K
        && min_p <= 0.0
}

/// Apply temperature scaling to logits
///
/// # Arguments
/// * `logits` - Raw logits from model [vocab_size] or [batch, vocab_size]
/// * `temperature` - Temperature value (must be > 0)
///
/// # Returns
/// Scaled logits
pub fn apply_temperature(logits: &MxArray, temperature: f64) -> Result<MxArray> {
    if temperature == 1.0 {
        // Return a clone (shares the Rc, no new handle)
        return Ok(logits.clone());
    }
    if temperature <= 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            "Temperature must be positive".to_string(),
        ));
    }
    logits.div_scalar(temperature)
}

/// Apply top-k sampling filter
/// Keeps only the top k highest logits, sets others to -Infinity
///
/// Reference: https://github.com/ml-explore/mlx-examples/blob/main/llms/mlx_lm/sample_utils.py
///
/// # Arguments
/// * `logits` - Input logits [vocab_size] or [batch, vocab_size]
/// * `k` - Number of top tokens to keep
///
/// # Returns
/// Filtered logits with same shape
pub fn apply_top_k(logits: &MxArray, k: i32) -> Result<MxArray> {
    if k <= 0 {
        return Ok(logits.clone());
    }

    // OPTIMIZED: Get ndim and vocab_size without copying entire shape
    let ndim = logits.ndim()? as usize;
    if ndim == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "applyTopK: expected logits with shape [vocab_size] or [batch, vocab_size], got scalar"
                .to_string(),
        ));
    }

    let vocab_size = logits.shape_at((ndim - 1) as u32)?;

    if k as i64 >= vocab_size {
        return Ok(logits.clone()); // No filtering needed
    }

    // Sort indices in ascending order (argsort default)
    let sorted_indices = logits.argsort(Some(-1))?;

    // Get the k-th largest value
    // In ascending sorted order, k-th largest is at position (vocab_size - k)
    let kth_position = vocab_size - (k as i64);

    // Need full shape for slicing and broadcast_to (only get when required)
    let shape = logits.shape()?;
    let (starts, stops) = if shape.len() == 1 {
        (vec![kth_position], vec![kth_position + 1])
    } else {
        (vec![0, kth_position], vec![shape[0], kth_position + 1])
    };

    let kth_indices = sorted_indices.slice(&starts, &stops)?;
    let kth_values = logits.take_along_axis(&kth_indices, -1)?;

    // Create mask: logits >= kth_value (keep top k)
    let mask = logits.greater_equal(&kth_values)?;

    // Set non-top-k values to -inf using where
    let neg_inf = MxArray::scalar_float(-f64::INFINITY)?;
    let neg_inf_broadcast = neg_inf.broadcast_to(&shape)?;

    mask.where_(logits, &neg_inf_broadcast)
}

/// Apply top-p (nucleus) sampling filter
/// Keeps tokens with cumulative probability < p, sets others to -Infinity
///
/// Reference: mlx-lm/mlx_lm/sample_utils.py apply_top_p
/// https://github.com/ml-explore/mlx-examples/blob/main/llms/mlx_lm/sample_utils.py#L202
///
/// Simplified threshold-based approach:
/// 1. Convert logits to probabilities via softmax
/// 2. Sort probs in DESCENDING order (highest first)
/// 3. Compute cumulative sum
/// 4. Find the minimum probability where cumsum >= p
/// 5. Keep all tokens with prob >= this minimum threshold
///
/// This is equivalent to MLX-LM but avoids the complex unsort operation
///
/// # Arguments
/// * `logits` - Input logits [vocab_size] or [batch, vocab_size]
/// * `p` - Cumulative probability threshold (0 < p <= 1.0)
///
/// # Returns
/// Filtered logits with same shape
pub fn apply_top_p(logits: &MxArray, p: f64) -> Result<MxArray> {
    if p >= 1.0 {
        return Ok(logits.clone());
    }
    if p <= 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            "Top-p must be in range (0, 1]".to_string(),
        ));
    }

    // OPTIMIZED: Get ndim without copying entire shape initially
    let ndim = logits.ndim()? as usize;
    if ndim == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "applyTopP: expected logits with shape [vocab_size] or [batch, vocab_size], got scalar"
                .to_string(),
        ));
    }

    // ⚡ OPTIMIZATION: Work with logprobs instead of probs for better numerical stability
    // This matches Python mlx-lm's approach and avoids expensive exp() on all 151K values
    let logprobs = Activations::log_softmax(logits, Some(-1))?;

    // Sort logprobs in DESCENDING order (negate to sort descending)
    let neg_logprobs = logprobs.mul_scalar(-1.0)?;
    let sorted_indices = neg_logprobs.argsort(Some(-1))?;

    // Convert to probs only for the sorted values (for cumsum)
    let sorted_logprobs = logprobs.take_along_axis(&sorted_indices, -1)?;
    let sorted_probs = sorted_logprobs.exp()?;

    // Compute cumulative sum (from highest to lowest probability)
    let cumulative_probs = sorted_probs.cumsum(-1)?;

    // Create mask: keep tokens where cumsum - current_prob < p
    // This ensures we include tokens that bring cumsum up to (not past) p
    // Equivalently: keep where previous cumsum < p
    let prev_cumsum = cumulative_probs.sub(&sorted_probs)?; // cumsum before adding current token
    let p_threshold = MxArray::scalar_float(p)?;
    let keep_sorted = prev_cumsum.less(&p_threshold)?;

    // Find minimum kept probability as threshold
    // Set filtered probs to 2.0 (larger than any valid prob)
    let large_value = MxArray::scalar_float(2.0)?;
    let large_broadcast = large_value.broadcast_to(&sorted_probs.shape()?)?;
    let kept_probs = keep_sorted.where_(&sorted_probs, &large_broadcast)?;
    let min_kept_prob = kept_probs.min(Some(&[-1]), Some(true))?;

    // Keep all tokens in original order with prob >= min_kept_prob
    // Convert back to probabilities for comparison (only happens once)
    let probs = logprobs.exp()?;
    // Subtract small epsilon for floating point comparison
    let epsilon = MxArray::scalar_float(1e-10)?;
    let threshold_minus_eps = min_kept_prob.sub(&epsilon)?;
    let keep_mask = probs.greater_equal(&threshold_minus_eps)?;

    // Apply mask to original logits
    let neg_inf = MxArray::scalar_float(-f64::INFINITY)?;
    let shape = logits.shape()?; // Need for broadcast_to
    let neg_inf_broadcast = neg_inf.broadcast_to(&shape)?;

    keep_mask.where_(logits, &neg_inf_broadcast)
}

/// Apply min-p sampling filter
/// Keeps tokens with prob > min_p * max_prob, sets others to -Infinity
///
/// # Arguments
/// * `logits` - Input logits [vocab_size] or [batch, vocab_size]
/// * `min_p` - Minimum probability threshold relative to max (0 <= min_p < 1.0)
///
/// # Returns
/// Filtered logits with same shape
pub fn apply_min_p(logits: &MxArray, min_p: f64) -> Result<MxArray> {
    if min_p <= 0.0 {
        return Ok(logits.clone());
    }
    if min_p >= 1.0 {
        return Err(Error::new(
            Status::InvalidArg,
            "Min-p must be in range [0, 1)".to_string(),
        ));
    }

    // OPTIMIZED: Get ndim without copying entire shape initially
    let ndim = logits.ndim()? as usize;
    if ndim == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "applyMinP: expected logits with shape [vocab_size] or [batch, vocab_size], got scalar"
                .to_string(),
        ));
    }

    // Convert to probabilities using softmax
    let probs = Activations::softmax(logits, Some(-1))?;

    // Find max probability
    let max_prob = probs.max(Some(&[-1]), Some(true))?;

    // Compute threshold: min_p * max_prob
    let threshold = max_prob.mul_scalar(min_p)?;

    // Create mask: prob >= threshold
    let mask = probs.greater_equal(&threshold)?;

    // Set values below threshold to -inf
    let neg_inf = MxArray::scalar_float(-f64::INFINITY)?;
    let shape = logits.shape()?; // Need for broadcast_to
    let neg_inf_broadcast = neg_inf.broadcast_to(&shape)?;

    mask.where_(logits, &neg_inf_broadcast)
}

/// Apply all sampling filters and return filtered logits
/// Filters are applied in order: temperature -> top-k -> top-p -> min-p
///
/// # Arguments
/// * `logits` - Raw logits from model [vocab_size] or [batch, vocab_size]
/// * `config` - Sampling configuration
///
/// # Returns
/// Filtered logits ready for categorical sampling
pub fn apply_sampling(logits: &MxArray, config: Option<SamplingConfig>) -> Result<MxArray> {
    let cfg = config.unwrap_or_default();

    let temperature = cfg.temperature.unwrap_or(1.0);
    let top_k = cfg.top_k.unwrap_or(0);
    let top_p = cfg.top_p.unwrap_or(1.0);
    let min_p = cfg.min_p.unwrap_or(0.0);

    // Start with the original logits - use reference, create new arrays only when modifying
    let mut filtered_opt: Option<MxArray> = None;

    // Apply temperature
    if temperature != 1.0 {
        let input = filtered_opt.as_ref().unwrap_or(logits);
        filtered_opt = Some(apply_temperature(input, temperature)?);
    }

    // Apply top-k
    if top_k > 0 {
        let input = filtered_opt.as_ref().unwrap_or(logits);
        filtered_opt = Some(apply_top_k(input, top_k)?);
    }

    // Apply top-p
    if top_p < 1.0 {
        let input = filtered_opt.as_ref().unwrap_or(logits);
        filtered_opt = Some(apply_top_p(input, top_p)?);
    }

    // Apply min-p
    if min_p > 0.0 {
        let input = filtered_opt.as_ref().unwrap_or(logits);
        filtered_opt = Some(apply_min_p(input, min_p)?);
    }

    // If no filtering was applied, return the original; otherwise return the filtered result
    match filtered_opt {
        Some(filtered) => Ok(filtered),
        None => Ok(logits.clone()), // No filters applied, return as-is (lazy clone, no GPU copy)
    }
}

/// Sample from logits using categorical distribution
/// Applies sampling filters first, then samples
///
/// # Arguments
/// * `logits` - Raw logits from model [vocab_size] or [batch, vocab_size]
/// * `config` - Sampling configuration
///
/// # Returns
/// Sampled token indices [1] or [batch]
pub fn sample(logits: &MxArray, config: Option<SamplingConfig>) -> Result<MxArray> {
    // Use optimized compiled path for better performance
    sample_compiled(logits, config)
}

/// Sample using optimized path - fully compiled C++ implementation.
///
/// This is faster because the ENTIRE sampling chain runs as one fused operation:
/// - Converts logits to logprobs
/// - Applies top_k, top_p, min_p filters
/// - Applies temperature and samples
///
/// All in one call with minimal FFI overhead!
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn sample_compiled(logits: &MxArray, config: Option<SamplingConfig>) -> Result<MxArray> {
    sample_compiled_impl(logits, config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sample_compiled(logits: &MxArray, config: Option<SamplingConfig>) -> Result<MxArray> {
    sample_compiled_impl(logits, config)
}

fn sample_compiled_impl(logits: &MxArray, config: Option<SamplingConfig>) -> Result<MxArray> {
    let cfg = config.unwrap_or_default();
    let temperature = cfg.temperature.unwrap_or(1.0);
    let top_k = cfg.top_k.unwrap_or(0);
    let top_p = cfg.top_p.unwrap_or(1.0);
    let min_p = cfg.min_p.unwrap_or(0.0);

    // Use the fully compiled C++ sampling function
    // This matches MLX-LM's approach: entire sampling chain in one operation
    let handle = unsafe {
        sys::mlx_compiled_sample_full(
            logits.handle.0,
            temperature as f32,
            top_k,
            top_p as f32,
            min_p as f32,
            sampler_parity_mode().ffi_code(),
        )
    };
    MxArray::from_handle(handle, "compiled_sample_full")
}

/// Whether fused zero-sort Metal AR sampling (and GPU presence-bitmap updates)
/// is available on the active Metal GPU device.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn metal_sample_ar_supported() -> bool {
    unsafe { sys::mlx_metal_sample_ar_supported() }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn metal_sample_ar_supported() -> bool {
    unsafe { sys::mlx_metal_sample_ar_supported() }
}

mod rng_state_vis {
    use mlx_sys as sys;
    use napi::bindgen_prelude::*;

    /// Thread-local snapshot of MLX's default PRNG state
    /// (`mlx::core::random::KeySequence::default_()`).
    ///
    /// Capturing and restoring perform only a shallow refcount copy of the
    /// underlying key array (zero GPU sync / zero GPU dispatch), enabling
    /// 1-token-ahead speculative stochastic sampling to roll back MLX's RNG
    /// exactly on terminal or fallback steps.
    pub struct RngState {
        ptr: *mut sys::mlx_rng_state,
    }

    impl RngState {
        pub fn save() -> Result<Self> {
            let ptr = unsafe { sys::mlx_rng_state_save() };
            if ptr.is_null() {
                return Err(Error::new(
                    Status::GenericFailure,
                    "Failed to save MLX RNG state",
                ));
            }
            Ok(Self { ptr })
        }

        /// Restore this thread's MLX default PRNG state to the snapshot and
        /// release the handle.
        pub fn restore(self) {
            unsafe { sys::mlx_rng_state_restore(self.ptr) };
        }
    }

    impl Drop for RngState {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { sys::mlx_rng_state_delete(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Scope guard that snapshots MLX's thread-local default PRNG key on
    /// construction and restores it on [`Drop`] unless [`Self::commit`] is called.
    pub struct RngRollbackGuard {
        state: Option<RngState>,
    }

    impl RngRollbackGuard {
        pub fn save() -> Result<Self> {
            Ok(Self {
                state: Some(RngState::save()?),
            })
        }

        /// Keep the speculative RNG advance (drop the saved snapshot without
        /// restoring it).
        pub fn commit(mut self) {
            let _ = self.state.take();
        }
    }

    impl Drop for RngRollbackGuard {
        fn drop(&mut self) {
            if let Some(state) = self.state.take() {
                state.restore();
            }
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use rng_state_vis::RngRollbackGuard;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use rng_state_vis::{RngRollbackGuard, RngState};

/// Fused zero-sort Metal AR sampling with optional GPU presence bitmap,
/// optional 1-element GPU pending token, and optional suppressed token ID.
///
/// Returns `Ok(None)` without advancing MLX's RNG when unsupported (non-Metal,
/// CPU device, `sampler_parity_mode != Current`, greedy temperature, `float16`,
/// `top_k > 256`, `rows > 64`, `vocab > 1<<24`, non-finite parameters), so
/// callers can fall back cleanly to the standard penalty + `sample` path.
#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn try_metal_sample_with_presence(
    logits: &MxArray,
    presence_bitmap: Option<&MxArray>,
    pending_token: Option<&MxArray>,
    presence_penalty: f64,
    suppressed_token: Option<u32>,
    config: Option<SamplingConfig>,
) -> Result<Option<MxArray>> {
    try_metal_sample_with_presence_impl(
        logits,
        presence_bitmap,
        pending_token,
        presence_penalty,
        suppressed_token,
        config,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn try_metal_sample_with_presence(
    logits: &MxArray,
    presence_bitmap: Option<&MxArray>,
    pending_token: Option<&MxArray>,
    presence_penalty: f64,
    suppressed_token: Option<u32>,
    config: Option<SamplingConfig>,
) -> Result<Option<MxArray>> {
    try_metal_sample_with_presence_impl(
        logits,
        presence_bitmap,
        pending_token,
        presence_penalty,
        suppressed_token,
        config,
    )
}

fn try_metal_sample_with_presence_impl(
    logits: &MxArray,
    presence_bitmap: Option<&MxArray>,
    pending_token: Option<&MxArray>,
    presence_penalty: f64,
    suppressed_token: Option<u32>,
    config: Option<SamplingConfig>,
) -> Result<Option<MxArray>> {
    let mode = sampler_parity_mode();
    if mode != SamplerParityMode::Current {
        return Ok(None);
    }
    let cfg = config.unwrap_or_default();
    let temperature = cfg.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || is_greedy_temperature(temperature) {
        return Ok(None);
    }
    if !presence_penalty.is_finite() {
        return Ok(None);
    }
    let top_k = cfg.top_k.unwrap_or(0);
    let top_p = cfg.top_p.unwrap_or(1.0);
    let min_p = cfg.min_p.unwrap_or(0.0);
    // Match `apply_presence_penalty_impl`: `penalty.abs() < 1e-10` is a no-op.
    let eff_penalty = if presence_penalty.abs() < 1e-10 {
        0.0f32
    } else {
        presence_penalty as f32
    };
    let bitmap_ptr = presence_bitmap
        .map(|a| a.handle.0)
        .unwrap_or(std::ptr::null_mut());
    let pending_ptr = pending_token
        .map(|a| a.handle.0)
        .unwrap_or(std::ptr::null_mut());
    let suppressed_id = suppressed_token.unwrap_or(u32::MAX);

    let handle = unsafe {
        sys::mlx_metal_sample_with_presence(
            logits.handle.0,
            bitmap_ptr,
            pending_ptr,
            temperature as f32,
            top_k,
            top_p as f32,
            min_p as f32,
            eff_penalty,
            suppressed_id,
            mode.ffi_code(),
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "metal_sample_with_presence",
    )?))
}

/// Build the normalized probability distribution that `sample`/`sample_compiled`
/// draws from, using the EXACT same compiled filter chain (`top_k`, `top_p`,
/// `min_p`) and active `sampler_parity_mode()`.
///
/// The returned array is `softmax(filtered_logits * inv_temp)` over the last
/// axis (filtered-out tokens are exactly 0). `inv_temp` is `1/temperature` in
/// the default mode and `1.0` in MTPLX parity mode (where temperature is folded
/// into `filtered_logits` upstream), matching the compiled sampler exactly. Use
/// it for stochastic MTP
/// acceptance so the proposal density `q` (draft logits) and target density `p`
/// (verify logits) match the distribution the token was actually drawn from —
/// preserving Leviathan-Chen exactness for arbitrary temperature/top_k/top_p/
/// min_p and both parity modes.
///
/// NOTE: at `temperature <= 1e-6` the sampler is argmax-only and the acceptance
/// path ignores `q`/`p`. This wrapper forwards `temperature == 0.0` to the C++
/// argmax one-hot path; callers on the greedy accept shortcut should simply not
/// call this. Shape and dtype mirror `logits` (last-axis softmax); cast to f32
/// for the accept math.
pub fn sampling_distribution(logits: &MxArray, config: Option<SamplingConfig>) -> Result<MxArray> {
    let cfg = config.unwrap_or_default();
    let temperature = cfg.temperature.unwrap_or(1.0);
    let top_k = cfg.top_k.unwrap_or(0);
    let top_p = cfg.top_p.unwrap_or(1.0);
    let min_p = cfg.min_p.unwrap_or(0.0);

    let handle = unsafe {
        sys::mlx_compiled_sampling_distribution(
            logits.handle.0,
            temperature as f32,
            top_k,
            top_p as f32,
            min_p as f32,
            sampler_parity_mode().ffi_code(),
        )
    };
    MxArray::from_handle(handle, "compiled_sampling_distribution")
}

/// Sample and return both token and logprobs (eliminates redundant computation)
///
/// Key optimization from mlx-lm: compute logprobs ONCE and use for both:
/// 1. Sampling (with filters applied)
/// 2. Return value (original, unfiltered)
///
/// Returns the original log probabilities alongside the filtered draw. Random
/// key acquisition stays outside C++ compiled graphs so every call advances
/// MLX's global random state.
///
/// # Returns
/// Tuple of (sampled_token, logprobs_array)
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn sample_and_logprobs(
    logits: &MxArray,
    config: Option<SamplingConfig>,
) -> Result<(MxArray, MxArray)> {
    sample_and_logprobs_impl(logits, config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sample_and_logprobs(
    logits: &MxArray,
    config: Option<SamplingConfig>,
) -> Result<(MxArray, MxArray)> {
    sample_and_logprobs_impl(logits, config)
}

fn sample_and_logprobs_impl(
    logits: &MxArray,
    config: Option<SamplingConfig>,
) -> Result<(MxArray, MxArray)> {
    let cfg = config.unwrap_or_default();
    let temperature = cfg.temperature.unwrap_or(1.0);
    let top_k = cfg.top_k.unwrap_or(0);
    let top_p = cfg.top_p.unwrap_or(1.0);
    let min_p = cfg.min_p.unwrap_or(0.0);

    let mut token_handle: *mut sys::mlx_array = std::ptr::null_mut();
    let mut logprobs_handle: *mut sys::mlx_array = std::ptr::null_mut();

    unsafe {
        sys::mlx_compiled_sample_and_logprobs(
            logits.handle.0,
            temperature as f32,
            top_k,
            top_p as f32,
            min_p as f32,
            sampler_parity_mode().ffi_code(),
            &mut token_handle,
            &mut logprobs_handle,
        );
    }

    let token = MxArray::from_handle(token_handle, "sample_token")?;
    let logprobs = MxArray::from_handle(logprobs_handle, "sample_logprobs")?;

    Ok((token, logprobs))
}

/// Build sparse probability rows that match `sample_compiled` for supported
/// stochastic top-k samplers.
///
/// This is the MTPLX-style fast path for MTP acceptance: do the full-vocab
/// work on-device (`top_k` + logsumexp), copy only `[rows, top_k]` token IDs
/// and weights to CPU, then run probability-ratio acceptance on those tiny
/// distributions.
///
/// Default semantics intentionally mirror `mlx_compiled_sample_full`:
///   1. pick top-k support from unscaled logits/logprobs,
///   2. apply top-p on that support using the unscaled probability tail,
///   3. sample from `softmax(logits / temperature)` over the kept support.
///
/// With `MLX_MTP_SAMPLER_PARITY=mtplx`, the support probabilities are computed
/// from `softmax(logits / temperature)` before top-p filtering, matching MTPLX's
/// fast sparse sampler for its public `temp=0.6` path.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn sparse_distributions_from_logits(
    logits: &MxArray,
    config: &SamplingConfig,
) -> Result<Option<SparseDistributionRows>> {
    sparse_distributions_from_logits_with_mode(logits, config, sampler_parity_mode())
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sparse_distributions_from_logits(
    logits: &MxArray,
    config: &SamplingConfig,
) -> Result<Option<SparseDistributionRows>> {
    sparse_distributions_from_logits_with_mode(logits, config, sampler_parity_mode())
}

#[cfg(not(feature = "test-hooks"))]
fn sparse_distributions_from_logits_with_mode(
    logits: &MxArray,
    config: &SamplingConfig,
    mode: SamplerParityMode,
) -> Result<Option<SparseDistributionRows>> {
    sparse_distributions_from_logits_with_mode_impl(logits, config, mode)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sparse_distributions_from_logits_with_mode(
    logits: &MxArray,
    config: &SamplingConfig,
    mode: SamplerParityMode,
) -> Result<Option<SparseDistributionRows>> {
    sparse_distributions_from_logits_with_mode_impl(logits, config, mode)
}

fn sparse_distributions_from_logits_with_mode_impl(
    logits: &MxArray,
    config: &SamplingConfig,
    mode: SamplerParityMode,
) -> Result<Option<SparseDistributionRows>> {
    if !sparse_distribution_supported(config) {
        return Ok(None);
    }

    let temperature = config.temperature.unwrap_or(1.0);
    let top_k = config.top_k.unwrap_or(0);
    let top_p = config.top_p.unwrap_or(1.0);

    let shape = logits.shape()?;
    let shape_vec: Vec<i64> = shape.as_ref().to_vec();
    if shape_vec.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "sparse_distributions_from_logits: expected at least 1D logits".to_string(),
        ));
    }
    let vocab_size_i64 = *shape_vec.last().ok_or_else(|| {
        Error::new(
            Status::InvalidArg,
            "sparse_distributions_from_logits: expected at least 1D logits".to_string(),
        )
    })?;
    if vocab_size_i64 <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "sparse_distributions_from_logits: invalid vocab size {}",
                vocab_size_i64
            ),
        ));
    }
    let vocab_size = vocab_size_i64 as usize;
    let rows = if shape_vec.len() == 1 {
        1usize
    } else {
        shape_vec[..shape_vec.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &dim| {
                if dim <= 0 {
                    None
                } else {
                    acc.checked_mul(dim as usize)
                }
            })
            .ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    format!(
                        "sparse_distributions_from_logits: invalid logits shape {:?}",
                        shape_vec
                    ),
                )
            })?
    };

    let width = usize::min(top_k as usize, vocab_size);
    if width == 0 || width > SPARSE_DISTRIBUTION_MAX_TOP_K as usize {
        return Ok(None);
    }

    let rows_i64 = rows as i64;
    let width_i64 = width as i64;
    let logits_2d = logits
        .astype(DType::Float32)?
        .reshape(&[rows_i64, vocab_size_i64])?;
    let sampler_logits_2d = if mode == SamplerParityMode::Mtplx {
        logits_2d.div_scalar(temperature)?
    } else {
        logits_2d.clone()
    };

    let neg_logits = sampler_logits_2d.mul_scalar(-1.0)?;
    let partitioned = neg_logits.argpartition((width as i32) - 1, Some(-1))?;
    let top_idx = partitioned.slice(&[0, 0], &[rows_i64, width_i64])?;
    let top_vals = sampler_logits_2d.take_along_axis(&top_idx, -1)?;

    // `argpartition` leaves the first k items unordered. Sort the tiny support
    // descending by sampler logit so the CPU top-p tail pass is deterministic.
    let sort_order = top_vals.mul_scalar(-1.0)?.argsort(Some(-1))?;
    let top_idx = top_idx.take_along_axis(&sort_order, -1)?;
    let top_vals = top_vals.take_along_axis(&sort_order, -1)?;

    // These probabilities are only used to reproduce the sampler's top-p
    // support. In MTPLX parity mode the logits are already temperature-scaled.
    let log_total = sampler_logits_2d.logsumexp(Some(&[-1]), Some(true))?;
    let base_probs = top_vals.sub(&log_total)?.exp()?.astype(DType::Float32)?;

    MxArray::eval_arrays(&[&top_idx, &top_vals, &base_probs])?;
    let token_ids: Vec<i32> = top_idx.to_int32()?.to_vec();
    let top_values: Vec<f32> = top_vals.to_float32()?.to_vec();
    let base_probs: Vec<f32> = base_probs.to_float32()?.to_vec();

    let mut out_probs = vec![0.0f64; rows * width];
    let mut out_ids = vec![0i32; rows * width];
    let apply_top_p = top_p > 0.0 && top_p < 1.0;

    for row in 0..rows {
        let start = row * width;
        let end = start + width;
        out_ids[start..end].copy_from_slice(&token_ids[start..end]);

        let mut keep = vec![true; width];
        if apply_top_p {
            keep.fill(false);

            if mode == SamplerParityMode::Mtplx {
                let mut cumulative_before = 0.0f64;
                for j in 0..width {
                    keep[j] = cumulative_before < top_p;
                    let p = f64::from(base_probs[start + j]);
                    if p.is_finite() && p > 0.0 {
                        cumulative_before += p;
                    }
                }
                if !keep.is_empty() {
                    keep[0] = true;
                }
            } else {
                let threshold = (1.0 - (top_p - 1e-7)).clamp(0.0, 1.0);
                let mut low_tail = 0.0f64;
                for j in (0..width).rev() {
                    let p = f64::from(base_probs[start + j]);
                    if p.is_finite() && p > 0.0 {
                        low_tail += p;
                    }
                    keep[j] = low_tail > threshold;
                }
            }

            if !keep.iter().any(|&v| v) {
                keep[0] = true;
            }
        }

        let mut max_scaled = f64::NEG_INFINITY;
        for j in 0..width {
            if keep[j] {
                let scaled = if mode == SamplerParityMode::Mtplx {
                    f64::from(top_values[start + j])
                } else {
                    f64::from(top_values[start + j]) / temperature
                };
                if scaled.is_finite() {
                    max_scaled = max_scaled.max(scaled);
                }
            }
        }
        if !max_scaled.is_finite() {
            out_probs[start] = 1.0;
            continue;
        }

        let mut total = 0.0f64;
        for j in 0..width {
            if keep[j] {
                let scaled = if mode == SamplerParityMode::Mtplx {
                    f64::from(top_values[start + j])
                } else {
                    f64::from(top_values[start + j]) / temperature
                };
                let weight = (scaled - max_scaled).exp();
                if weight.is_finite() && weight > 0.0 {
                    out_probs[start + j] = weight;
                    total += weight;
                }
            }
        }

        if !total.is_finite() || total <= 0.0 {
            out_probs[start] = 1.0;
            continue;
        }
        for j in 0..width {
            out_probs[start + j] /= total;
        }
    }

    Ok(Some(SparseDistributionRows {
        token_ids: out_ids,
        probs: out_probs,
        rows,
        width,
        vocab_size,
    }))
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn accept_with_residual_sparse<R: Rng + ?Sized>(
    target_p: SparseDistributionRef<'_>,
    draft_q: SparseDistributionRef<'_>,
    draft_id: i32,
    rng: &mut R,
) -> Result<(bool, i32)> {
    accept_with_residual_sparse_impl(target_p, draft_q, draft_id, rng)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn accept_with_residual_sparse<R: Rng + ?Sized>(
    target_p: SparseDistributionRef<'_>,
    draft_q: SparseDistributionRef<'_>,
    draft_id: i32,
    rng: &mut R,
) -> Result<(bool, i32)> {
    accept_with_residual_sparse_impl(target_p, draft_q, draft_id, rng)
}

fn accept_with_residual_sparse_impl<R: Rng + ?Sized>(
    target_p: SparseDistributionRef<'_>,
    draft_q: SparseDistributionRef<'_>,
    draft_id: i32,
    rng: &mut R,
) -> Result<(bool, i32)> {
    if draft_id < 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "accept_with_residual_sparse: draft_id must be non-negative, got {}",
                draft_id
            ),
        ));
    }
    if (draft_id as usize) >= target_p.vocab_size || target_p.vocab_size != draft_q.vocab_size {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "accept_with_residual_sparse: draft_id/vocab mismatch draft_id={} target_vocab={} draft_vocab={}",
                draft_id, target_p.vocab_size, draft_q.vocab_size
            ),
        ));
    }

    let p = target_p.probability(draft_id);
    let q = draft_q.probability(draft_id);
    let accept_prob = acceptance_probability_from_probs(p, q);

    let u: f64 = rng.random();
    if u < accept_prob {
        return Ok((true, draft_id));
    }

    let mut residual_ids = Vec::with_capacity(target_p.token_ids.len());
    let mut residual_probs = Vec::with_capacity(target_p.probs.len());
    let mut total = 0.0f64;
    for (&token_id, &p_t) in target_p.token_ids.iter().zip(target_p.probs.iter()) {
        if !p_t.is_finite() || p_t <= 0.0 {
            continue;
        }
        let residual = (p_t - draft_q.probability(token_id)).max(0.0);
        if residual > 0.0 && residual.is_finite() {
            residual_ids.push(token_id);
            residual_probs.push(residual);
            total += residual;
        }
    }

    if !total.is_finite() || total <= 0.0 {
        return Ok((false, target_p.sample(rng)?));
    }
    for prob in &mut residual_probs {
        *prob /= total;
    }
    Ok((
        false,
        sample_sparse_slices(&residual_ids, &residual_probs, rng)?,
    ))
}

/// Exact speculative acceptance for a dense target distribution and a sparse
/// proposal. DFlash2's selector has only 16 candidates even when the target
/// sampler has full-vocabulary support.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn accept_with_residual_dense_target_sparse_draft<R: Rng + ?Sized>(
    target_p: &MxArray,
    draft_q: SparseDistributionRef<'_>,
    draft_id: i32,
    rng: &mut R,
) -> Result<(bool, i32)> {
    accept_with_residual_dense_target_sparse_draft_impl(target_p, draft_q, draft_id, rng)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn accept_with_residual_dense_target_sparse_draft<R: Rng + ?Sized>(
    target_p: &MxArray,
    draft_q: SparseDistributionRef<'_>,
    draft_id: i32,
    rng: &mut R,
) -> Result<(bool, i32)> {
    accept_with_residual_dense_target_sparse_draft_impl(target_p, draft_q, draft_id, rng)
}

fn accept_with_residual_dense_target_sparse_draft_impl<R: Rng + ?Sized>(
    target_p: &MxArray,
    draft_q: SparseDistributionRef<'_>,
    draft_id: i32,
    rng: &mut R,
) -> Result<(bool, i32)> {
    if draft_id < 0 || target_p.ndim()? as usize != 1 {
        return Err(Error::new(
            Status::InvalidArg,
            "dense-target/sparse-draft acceptance requires a non-negative draft id and 1D target"
                .to_string(),
        ));
    }
    let vocab = target_p.shape_at(0)? as usize;
    if vocab != draft_q.vocab_size || draft_id as usize >= vocab {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "dense-target/sparse-draft vocab mismatch: target={vocab} draft={} id={draft_id}",
                draft_q.vocab_size
            ),
        ));
    }

    let target = target_p.astype(DType::Float32)?;
    target.eval();
    let p = f64::from(target.item_at_float32(draft_id as usize)?);
    let q = draft_q.probability(draft_id);
    let u: f64 = rng.random();
    if u < acceptance_probability_from_probs(p, q) {
        return Ok((true, draft_id));
    }

    // Rejection is the cold branch. Scatter only the selector's tiny support
    // into a dense GPU row, then use the same MLX residual/categorical path as
    // dense speculative acceptance. Accepted proposals never copy the full
    // target distribution to CPU.
    let ids = MxArray::from_int32(draft_q.token_ids, &[draft_q.token_ids.len() as i64])?;
    let values = draft_q
        .probs
        .iter()
        .map(|&prob| prob as f32)
        .collect::<Vec<_>>();
    let values = MxArray::from_float32(&values, &[values.len() as i64])?;
    let sparse_dense =
        MxArray::zeros(&[vocab as i64], Some(DType::Float32))?.put_along_axis(&ids, &values, 0)?;
    let residual = target.sub(&sparse_dense)?.clip(Some(0.0), None)?;
    Ok((
        false,
        sample_residual_distribution(&target, &residual, rng)?,
    ))
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn acceptance_probability_from_probs(p: f64, q: f64) -> f64 {
    acceptance_probability_from_probs_impl(p, q)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn acceptance_probability_from_probs(p: f64, q: f64) -> f64 {
    acceptance_probability_from_probs_impl(p, q)
}

fn acceptance_probability_from_probs_impl(p: f64, q: f64) -> f64 {
    if q <= 0.0 {
        if p > 0.0 { 1.0 } else { 0.0 }
    } else {
        (p / q).min(1.0)
    }
}

/// Speculative-sampling acceptance step (Leviathan-Chen theorem).
///
/// `p_target` and `p_draft` are probability distributions of shape `[vocab]`
/// (softmax already applied; not logits). `draft_id` is the token the
/// drafter sampled. Returns `(accepted, out_token)`:
///   - `accepted = true`  ⇒ `out_token == draft_id`. The drafter wins.
///   - `accepted = false` ⇒ `out_token` is a fresh sample from the residual
///     distribution `(p_target - p_draft)+ / sum`. The drafter loses and
///     the verifier's correction is emitted instead.
///
/// Ratio is computed in fp32; BF16 underflows on small `q` and breaks
/// exactness (see MTPLX `sampling.py:143-148`).
///
/// **T=0 (greedy) degeneracy.** When `sampling_config.temperature <= 1e-6`
/// the entire decoding path collapses to argmax — both the drafter (via
/// `sample()` ⇒ `compiled_sample_full`) and any non-speculative reference
/// run pick `argmax(logits)` deterministically. To preserve byte-exact
/// parity between AR and MTP at T=0 we MUST take the same argmax-only
/// branch here instead of running the stochastic ratio + categorical
/// pipeline, which would emit different tokens
/// even when both distributions agree on the argmax. Concretely:
///   - accept iff `argmax(p_target) == draft_id`
///   - on reject, emit `argmax(p_target)` (the residual `(p_target -
///     p_draft)+` has its maximum at the target argmax whenever the draft
///     mass concentrates on a non-argmax token, which is the only way to
///     enter this branch)
///
/// For T > 0 the existing stochastic Leviathan-Chen logic runs unchanged.
///
/// The caller-supplied `rng` supplies the acceptance coin and, on rejection,
/// one explicit device key for the residual draw. No global MLX key is used.
/// Degenerate residuals consume the same key and select argmax on device.
///
/// `residual.sum() == 0` (would only happen if `p_target == p_draft`
/// element-wise after the clip) falls back to `argmax(p_target)`. The
/// argmax fallback stays within `p_target`'s support; an exact correction
/// is impossible in the degenerate regime where the residual carries no
/// mass, so we pick the highest-probability target token instead.
// `pub(crate)`: the engine's `crate::engine::mtp_turn::run_mtp_cycle`
// speculative-decode helper is the production caller.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn accept_with_residual<R: Rng + ?Sized>(
    p_target: &MxArray,
    p_draft: &MxArray,
    draft_id: i32,
    sampling_config: &SamplingConfig,
    rng: &mut R,
) -> Result<(bool, i32)> {
    accept_with_residual_impl(p_target, p_draft, draft_id, sampling_config, rng)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn accept_with_residual<R: Rng + ?Sized>(
    p_target: &MxArray,
    p_draft: &MxArray,
    draft_id: i32,
    sampling_config: &SamplingConfig,
    rng: &mut R,
) -> Result<(bool, i32)> {
    accept_with_residual_impl(p_target, p_draft, draft_id, sampling_config, rng)
}

fn accept_with_residual_impl<R: Rng + ?Sized>(
    p_target: &MxArray,
    p_draft: &MxArray,
    draft_id: i32,
    sampling_config: &SamplingConfig,
    rng: &mut R,
) -> Result<(bool, i32)> {
    if draft_id < 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "accept_with_residual: draft_id must be non-negative, got {}",
                draft_id
            ),
        ));
    }

    let ndim = p_target.ndim()? as usize;
    if ndim != 1 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "accept_with_residual: p_target must be 1D [vocab], got ndim={}",
                ndim
            ),
        ));
    }
    if p_draft.ndim()? as usize != 1 {
        return Err(Error::new(
            Status::InvalidArg,
            "accept_with_residual: p_draft must be 1D [vocab]".to_string(),
        ));
    }
    let vocab = p_target.shape_at(0)?;
    if p_draft.shape_at(0)? != vocab {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "accept_with_residual: p_target/p_draft vocab mismatch {} vs {}",
                vocab,
                p_draft.shape_at(0)?
            ),
        ));
    }
    if (draft_id as i64) >= vocab {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "accept_with_residual: draft_id {} out of bounds for vocab {}",
                draft_id, vocab
            ),
        ));
    }

    // T=0 (greedy) shortcut. See doc-comment above: must mirror the
    // argmax-only behavior of `sample()` at T=0 to maintain AR/MTP
    // parity. `sampling_config.temperature` is `Option<f64>` with the
    // default = 1.0; `None` also routes here as 1.0 (no shortcut).
    let temperature = sampling_config.temperature.unwrap_or(1.0);
    if is_greedy_temperature(temperature) {
        // fp32 for the argmax so we read from a deterministic dtype.
        let p_target_f32 = p_target.astype(DType::Float32)?;
        let argmax_arr = p_target_f32.argmax(0, None)?;
        argmax_arr.eval();
        let target_argmax = argmax_arr.item_at_int32(0)?;
        if target_argmax == draft_id {
            return Ok((true, draft_id));
        }
        return Ok((false, target_argmax));
    }

    // fp32 is mandatory — BF16 underflows on small q and breaks exactness.
    let p_target_f32 = p_target.astype(DType::Float32)?;
    let p_draft_f32 = p_draft.astype(DType::Float32)?;
    // `item_at_*` reads `arr.data<T>()[index]` directly, which requires the
    // underlying buffer to be materialized. Force evaluation before any
    // scalar extraction — one grouped eval so both arrays complete in a
    // single wait.
    MxArray::eval_arrays(&[&p_target_f32, &p_draft_f32])?;

    let idx = draft_id as usize;
    let p_t = p_target_f32.item_at_float32(idx)?;
    let p_d = p_draft_f32.item_at_float32(idx)?;

    // Clamp to 1.0 to handle the (legal) case where the draft underestimates
    // the target's probability for the drawn token.
    let p_accept = if p_d <= 0.0 {
        // Drafter assigned ~zero probability but still sampled `draft_id`.
        // Accept iff the target also gives it positive mass; otherwise the
        // draft is impossible under the target and must be rejected.
        if p_t > 0.0 { 1.0 } else { 0.0 }
    } else {
        (p_t / p_d).min(1.0)
    };

    let u: f64 = rng.random();
    // Strict `<` (not `<=`): `rng.random::<f64>()` is in `[0, 1)`, so the
    // `next_u64() == 0` path yields `u = 0.0` exactly. With `<=`, a
    // degenerate `p_accept = 0.0` (e.g. `p_target[draft_id] = 0` and
    // `p_draft[draft_id] > 0`) would accept a token of zero target mass and
    // break Leviathan-Chen exactness. With `<`, `p_accept = 0` always
    // rejects because `u >= 0`, and `p_accept = 1` always accepts because
    // `u < 1`.
    if u < f64::from(p_accept) {
        return Ok((true, draft_id));
    }

    // Rejected — sample from the residual distribution `(p_target - p_draft)+`.
    let diff = p_target_f32.sub(&p_draft_f32)?;
    let residual = diff.clip(Some(0.0), None)?;

    Ok((
        false,
        sample_residual_distribution(&p_target_f32, &residual, rng)?,
    ))
}

/// Select the correction or its degenerate argmax fallback on device. The
/// caller consumes one request-owned key for every rejected proposal, including
/// degenerate residuals, and waits only for the final selected token.
#[cfg(not(feature = "test-hooks"))]
fn sample_residual_distribution<R: Rng + ?Sized>(
    target: &MxArray,
    residual: &MxArray,
    rng: &mut R,
) -> Result<i32> {
    let selected = residual_draw_array(target, residual, rng)?;
    Ok(materialize_draft_tokens(&[selected])?[0])
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sample_residual_distribution<R: Rng + ?Sized>(
    target: &MxArray,
    residual: &MxArray,
    rng: &mut R,
) -> Result<i32> {
    let selected = residual_draw_array(target, residual, rng)?;
    Ok(materialize_draft_tokens(&[selected])?[0])
}

/// The lazy token [`sample_residual_distribution`] draws.
pub(crate) fn residual_draw_array<R: Rng + ?Sized>(
    target: &MxArray,
    residual: &MxArray,
    rng: &mut R,
) -> Result<MxArray> {
    let total = residual.sum(None, None)?;
    let valid = total
        .isfinite()?
        .logical_and(&total.greater(&MxArray::scalar_float(0.0)?)?)?;
    let normalized = residual.div(&total)?;
    let sampled = sample_dense_distribution_array(&normalized, rng)?;
    let fallback = target.argmax(0, None)?.astype(DType::Int32)?;
    valid.where_(&sampled, &fallback)
}

/// Shared context for penalty functions: validates inputs, slices to recent tokens,
/// and filters invalid IDs.
///
/// Returns `None` if no penalty should be applied (empty/invalid tokens).
struct PenaltyContext {
    /// The axis to operate on (last axis)
    last_axis: i32,
    /// Number of dimensions (1 or 2)
    ndim: usize,
    /// Valid token IDs after filtering (within vocab range, from recent context)
    valid_tokens: Vec<u32>,
}

impl PenaltyContext {
    /// Build an index MxArray from token IDs, shaped to match logit ndim.
    fn make_indices(&self, token_ids: &[u32]) -> Result<MxArray> {
        if self.ndim == 1 {
            MxArray::from_uint32(token_ids, &[token_ids.len() as i64])
        } else {
            MxArray::from_uint32(token_ids, &[1, token_ids.len() as i64])
        }
    }
}

fn prepare_penalty_context(
    logits: &MxArray,
    tokens: &[u32],
    context_size: i32,
) -> Result<Option<PenaltyContext>> {
    if tokens.is_empty() {
        return Ok(None);
    }

    if context_size <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("context_size must be positive, got {}", context_size),
        ));
    }

    // Take last context_size tokens
    let start_idx = tokens.len().saturating_sub(context_size as usize);
    let recent_tokens = &tokens[start_idx..];

    if recent_tokens.is_empty() {
        return Ok(None);
    }

    let ndim = logits.ndim()? as usize;
    if ndim == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "expected logits with shape [vocab_size] or [batch, vocab_size], got scalar"
                .to_string(),
        ));
    }

    let vocab_size = logits.shape_at((ndim - 1) as u32)?;

    let valid_tokens: Vec<u32> = recent_tokens
        .iter()
        .filter(|&&id| (id as i64) < vocab_size)
        .copied()
        .collect();

    if valid_tokens.is_empty() {
        return Ok(None);
    }

    Ok(Some(PenaltyContext {
        last_axis: ndim as i32 - 1,
        ndim,
        valid_tokens,
    }))
}

/// Apply repetition penalty to logits
///
/// Reduces the probability of tokens that have recently appeared in the generated sequence.
/// This helps prevent repetitive text generation.
///
/// Reference: mlx-lm/mlx_lm/sample_utils.py:make_repetition_penalty
/// Paper: https://arxiv.org/abs/1909.05858
///
/// # Arguments
/// * `logits` - Input logits [vocab_size] or [batch, vocab_size]
/// * `tokens` - Previously generated tokens (token IDs) to penalize
/// * `penalty` - Penalty factor (> 1.0 penalizes, < 1.0 encourages, 1.0 = no effect)
/// * `context_size` - Maximum number of recent tokens to consider (default: 20)
///
/// # Algorithm
/// For each token in the recent history (last context_size tokens):
/// - If logit < 0: multiply by penalty (make more negative)
/// - If logit ≥ 0: divide by penalty (reduce magnitude)
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn apply_repetition_penalty(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    apply_repetition_penalty_impl(logits, tokens, penalty, context_size)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apply_repetition_penalty(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    apply_repetition_penalty_impl(logits, tokens, penalty, context_size)
}

fn apply_repetition_penalty_impl(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    if penalty <= 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("Penalty must be positive, got {}", penalty),
        ));
    }

    if (penalty - 1.0).abs() < 1e-10 {
        return Ok(logits.clone());
    }

    let ctx = match prepare_penalty_context(logits, tokens, context_size.unwrap_or(20))? {
        Some(ctx) => ctx,
        None => return Ok(logits.clone()),
    };

    let indices = ctx.make_indices(&ctx.valid_tokens)?;

    // Gather logits at the penalized token positions
    let gathered = logits.take_along_axis(&indices, ctx.last_axis)?;

    // Asymmetric penalty: divide positive logits, multiply negative logits
    let zero = MxArray::scalar_float(0.0)?;
    let is_negative = gathered.less(&zero)?;
    let penalized_positive = gathered.div_scalar(penalty)?;
    let penalized_negative = gathered.mul_scalar(penalty)?;
    let penalized = is_negative.where_(&penalized_negative, &penalized_positive)?;

    logits.put_along_axis(&indices, &penalized, ctx.last_axis)
}

/// Apply presence penalty to logits
///
/// Subtracts a flat penalty from logits of any token that appeared at least once
/// in the context window. Matches OpenAI API `presence_penalty` semantics.
///
/// Reference: mlx-lm/mlx_lm/sample_utils.py:make_presence_penalty
///
/// # Arguments
/// * `logits` - Input logits [vocab_size] or [batch, vocab_size]
/// * `tokens` - Previously generated tokens (token IDs)
/// * `penalty` - Additive penalty to subtract (0.0 = disabled, recommended: 0.0-2.0)
/// * `context_size` - Maximum number of recent tokens to consider (default: 20)
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn apply_presence_penalty(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    apply_presence_penalty_impl(logits, tokens, penalty, context_size)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apply_presence_penalty(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    apply_presence_penalty_impl(logits, tokens, penalty, context_size)
}

fn apply_presence_penalty_impl(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    if penalty.abs() < 1e-10 {
        return Ok(logits.clone());
    }

    let mut ctx = match prepare_penalty_context(logits, tokens, context_size.unwrap_or(20))? {
        Some(ctx) => ctx,
        None => return Ok(logits.clone()),
    };

    // Deduplicate tokens in place — presence is binary (one or five occurrences = same penalty)
    ctx.valid_tokens.sort_unstable();
    ctx.valid_tokens.dedup();

    let indices = ctx.make_indices(&ctx.valid_tokens)?;
    let gathered = logits.take_along_axis(&indices, ctx.last_axis)?;
    let penalized = gathered.sub_scalar(penalty)?;

    logits.put_along_axis(&indices, &penalized, ctx.last_axis)
}

/// Apply frequency penalty to logits
///
/// Subtracts a penalty proportional to how many times each token appeared in the
/// context window. Matches OpenAI API `frequency_penalty` semantics.
///
/// Reference: mlx-lm/mlx_lm/sample_utils.py:make_frequency_penalty
///
/// # Arguments
/// * `logits` - Input logits [vocab_size] or [batch, vocab_size]
/// * `tokens` - Previously generated tokens (token IDs)
/// * `penalty` - Additive penalty per occurrence (0.0 = disabled, recommended: 0.0-2.0)
/// * `context_size` - Maximum number of recent tokens to consider (default: 20)
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn apply_frequency_penalty(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    apply_frequency_penalty_impl(logits, tokens, penalty, context_size)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apply_frequency_penalty(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    apply_frequency_penalty_impl(logits, tokens, penalty, context_size)
}

fn apply_frequency_penalty_impl(
    logits: &MxArray,
    tokens: &[u32],
    penalty: f64,
    context_size: Option<i32>,
) -> Result<MxArray> {
    if penalty.abs() < 1e-10 {
        return Ok(logits.clone());
    }

    let ctx = match prepare_penalty_context(logits, tokens, context_size.unwrap_or(20))? {
        Some(ctx) => ctx,
        None => return Ok(logits.clone()),
    };

    // Count frequency of each token on CPU — O(context_size), max ~256 iterations
    let mut freq_map = std::collections::HashMap::new();
    for &id in &ctx.valid_tokens {
        *freq_map.entry(id).or_insert(0u32) += 1;
    }

    // For tokens that appear once, use sub_scalar (same as presence penalty).
    // For mixed frequencies, build a per-token penalty array.
    let unique_ids: Vec<u32> = freq_map.keys().copied().collect();
    let all_single = freq_map.values().all(|&c| c == 1);

    let indices = ctx.make_indices(&unique_ids)?;
    let gathered = logits.take_along_axis(&indices, ctx.last_axis)?;

    let penalized = if all_single {
        // All tokens appear once — flat subtract like presence penalty
        gathered.sub_scalar(penalty)?
    } else {
        // Mixed frequencies — per-token penalty array
        let freq_penalties: Vec<f32> = unique_ids
            .iter()
            .map(|id| freq_map[id] as f32 * penalty as f32)
            .collect();
        let penalty_array = if ctx.ndim == 1 {
            MxArray::from_float32(&freq_penalties, &[freq_penalties.len() as i64])?
        } else {
            MxArray::from_float32(&freq_penalties, &[1, freq_penalties.len() as i64])?
        };
        gathered.sub(&penalty_array)?
    };

    logits.put_along_axis(&indices, &penalized, ctx.last_axis)
}

/// Default repetition-cutoff parameters. All-zero = DISABLED, matching vLLM,
/// which ships no repetition-stop heuristic out of the box and relies on
/// `max_tokens` plus logit penalties (repetition / frequency / presence) to
/// shape repetition. Callers opt in by setting positive `ChatConfig` /
/// `GenerationConfig` values, which re-enable the `check_consecutive` /
/// `check_ngram` guards in [`check_repetition_cutoff`].
pub(crate) const DEFAULT_MAX_CONSECUTIVE_TOKENS: i32 = 0;
pub(crate) const DEFAULT_MAX_NGRAM_REPEATS: i32 = 0;
pub(crate) const DEFAULT_NGRAM_SIZE: i32 = 0;

/// Check if generation has fallen into a repetitive loop.
///
/// Detect degenerate repetitive generation and signal early termination.
///
/// Uses a two-tier approach inspired by vLLM's `RepetitionDetectionParams`:
///
/// 1. **Consecutive identical tokens** — fast O(n) scan from the tail.
///    Triggers when the same token repeats `max_consecutive` times in a row.
///
/// 2. **Range-based n-gram pattern detection** — checks ALL pattern sizes from 2
///    up to `max_pattern_size` (the `ngram_size` parameter). For each size, verifies
///    whether the tail contains `max_ngram_repeats` consecutive identical blocks.
///    This catches both short loops (2-token) and long phrase-level repetition
///    (50-100 tokens) that small models are prone to.
///
/// Cost per decode step: O(max_pattern_size × max_ngram_repeats), typically ~200 comparisons.
pub(crate) fn check_repetition_cutoff(
    tokens: &[u32],
    max_consecutive: i32,
    max_ngram_repeats: i32,
    ngram_size: i32, // treated as max_pattern_size
) -> Option<&'static str> {
    let len = tokens.len();
    if len < 2 {
        return None;
    }

    let check_consecutive = max_consecutive > 0;
    let check_ngram = max_ngram_repeats > 0 && ngram_size > 0;

    // 1. Check consecutive identical tokens (fast path)
    if check_consecutive {
        let last = tokens[len - 1];
        let mut consecutive = 1usize;
        for i in (0..len - 1).rev() {
            if tokens[i] == last {
                consecutive += 1;
                if consecutive >= max_consecutive as usize {
                    return Some("repetition");
                }
            } else {
                break;
            }
        }
    }

    // 2. Range-based pattern detection (vLLM-style)
    // Check all pattern sizes from 2 up to max_pattern_size. For each size,
    // verify if the last `pattern_len * min_count` tokens form a repeating block.
    if check_ngram {
        let max_pattern_size = ngram_size as usize;
        let min_count = max_ngram_repeats as usize;

        for pattern_len in 2..=max_pattern_size {
            let required = pattern_len * min_count;
            if len < required {
                continue;
            }

            let pattern = &tokens[len - pattern_len..];
            let mut repeats = 1usize;
            let mut pos = len - pattern_len;

            while repeats < min_count && pos >= pattern_len {
                pos -= pattern_len;
                if &tokens[pos..pos + pattern_len] == pattern {
                    repeats += 1;
                } else {
                    break;
                }
            }

            if repeats >= min_count {
                return Some("repetition");
            }
        }
    }

    None
}
