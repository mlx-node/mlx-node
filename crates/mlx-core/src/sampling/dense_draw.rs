//! Device categorical sampling with explicit per-draw keys. Probability rows
//! stay in the graph and can feed speculative acceptance without host scans.

use crate::array::MxArray;
use napi::bindgen_prelude::*;
use rand::{Rng, RngExt};

pub fn sample_dense_distribution<R: Rng + ?Sized>(
    distribution: &MxArray,
    rng: &mut R,
) -> Result<i32> {
    let token = sample_dense_distribution_array(distribution, rng)?;
    Ok(materialize_draft_tokens(&[token])?[0])
}

/// Consume one Rust RNG word as an explicit MLX key. This intentionally changes
/// the old inverse-CDF seed-to-token mapping, while preserving the categorical
/// distribution and keeping MLX's global random stream untouched. Invalid
/// probability mass is reported on materialization; it also consumes one key.
pub fn sample_dense_distribution_array<R: Rng + ?Sized>(
    distribution: &MxArray,
    rng: &mut R,
) -> Result<MxArray> {
    if distribution.ndim()? != 1
        || distribution.dtype()? != crate::array::DType::Float32
        || distribution.shape_at(0)? == 0
        || distribution.shape_at(0)? > i64::from(i32::MAX)
    {
        return Err(Error::from_reason(
            "Draft distribution must be a nonempty float32 row",
        ));
    }
    let raw = unsafe {
        mlx_sys::mlx_array_sample_probabilities(distribution.handle.0, rng.random::<u64>())
    };
    MxArray::from_handle(raw, "sample_probabilities")
}

/// Batched device categorical draw from `[M, V]` float32 probability rows using
/// `[M, 2]` uint32 explicit MLX keys (from [`explicit_keys_batch`]). Returns an
/// int32 `[M]` array where row `i` is bit-for-bit identical to
/// [`sample_dense_distribution_array`] on row `i` with `keys[i]`, and `-1`
/// reports no finite positive probability mass in that row.
pub fn sample_dense_distribution_batch_array(
    distributions: &MxArray,
    keys: &MxArray,
) -> Result<MxArray> {
    if distributions.ndim()? != 2
        || distributions.dtype()? != crate::array::DType::Float32
        || distributions.shape_at(0)? <= 0
        || distributions.shape_at(1)? <= 0
        || distributions.shape_at(1)? > i64::from(i32::MAX)
    {
        return Err(Error::from_reason(
            "Draft distributions batch must be a nonempty 2D [M, V] float32 array",
        ));
    }
    let rows = distributions.shape_at(0)?;
    if keys.ndim()? != 2
        || keys.dtype()? != crate::array::DType::Uint32
        || keys.shape_at(0)? != rows
        || keys.shape_at(1)? != 2
    {
        return Err(Error::from_reason(
            "Explicit key batch must be a 2D [M, 2] uint32 array matching distributions",
        ));
    }
    let raw = unsafe {
        mlx_sys::mlx_array_sample_probabilities_batch(distributions.handle.0, keys.handle.0)
    };
    MxArray::from_handle(raw, "sample_probabilities_batch")
}

/// [`sample_dense_distribution_array`] applied to `softmax` of a `[1, V]`
/// logits row divided by `temperature` (> 0), keeping only the values >= the
/// `top_k`-th largest when `0 < top_k < V`. Consumes one RNG word per call,
/// as that function does, and draws the same token for the same word. Metal
/// runs it as one kernel. Returns an int32 `[1, 1]` token.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
pub fn sample_logits_array<R: Rng + ?Sized>(
    logits: &MxArray,
    temperature: f64,
    top_k: i32,
    rng: &mut R,
) -> Result<MxArray> {
    let raw = unsafe {
        mlx_sys::mlx_array_sample_logits(
            logits.handle.0,
            temperature as f32,
            top_k,
            rng.random::<u64>(),
        )
    };
    MxArray::from_handle(raw, "sample_logits")
}

/// Construct a `[2]` uint32 MLX key tensor from a 64-bit seed (`[high, low]`),
/// matching `mlx_array_sample_logits` so compiled graphs can accept per-step
/// keys as tensor inputs without freezing RNG state into the tape.
#[allow(dead_code)]
pub fn explicit_key_array(seed: u64) -> Result<MxArray> {
    let words = [(seed >> 32) as u32, seed as u32];
    MxArray::from_uint32(&words, &[2])
}

/// Construct an `[N, 2]` uint32 MLX key batch tensor from `N` 64-bit seeds.
pub fn explicit_keys_batch(seeds: &[u64]) -> Result<MxArray> {
    let mut words = Vec::with_capacity(seeds.len() * 2);
    for &seed in seeds {
        words.push((seed >> 32) as u32);
        words.push(seed as u32);
    }
    MxArray::from_uint32(&words, &[seeds.len() as i64, 2])
}

/// Compile-safe keyed draw from a `[1, V]` logits row taking an explicit `[2]`
/// uint32 key array. Supports greedy (`temperature <= 1e-6`, no F32 upcast),
/// `top_k`, and in-threadgroup `top_p` nucleus filtering on Metal.
#[allow(dead_code)]
pub fn sample_logits_with_key(
    logits: &MxArray,
    key: &MxArray,
    temperature: f64,
    top_k: i32,
    top_p: f64,
) -> Result<MxArray> {
    let raw = unsafe {
        mlx_sys::mlx_array_sample_logits_with_key(
            logits.handle.0,
            key.handle.0,
            temperature as f32,
            top_k,
            top_p as f32,
        )
    };
    MxArray::from_handle(raw, "sample_logits_with_key")
}

/// Single-dispatch talker sampler: masks control tokens (`j >= valid_vocab &&
/// j != eos_id`), applies repetition penalty from `history` in registers, then
/// performs greedy argmax or temperature + `top_k` + `top_p` + Threefry2x32
/// Gumbel-max categorical draw.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn sample_talker_logits(
    logits: &MxArray,
    key: &MxArray,
    history: Option<&MxArray>,
    eos_id: i32,
    valid_vocab: i32,
    temperature: f64,
    top_k: i32,
    top_p: f64,
    rep_penalty: f64,
) -> Result<MxArray> {
    let raw = unsafe {
        mlx_sys::mlx_array_sample_talker_logits(
            logits.handle.0,
            key.handle.0,
            history.map_or(std::ptr::null_mut(), |h| h.handle.0),
            eos_id,
            valid_vocab,
            temperature as f32,
            top_k,
            top_p as f32,
            rep_penalty as f32,
        )
    };
    MxArray::from_handle(raw, "sample_talker_logits")
}

/// One completion boundary for a parallel or chained proposal. Keeping every
/// output alive also lets callers reject invalid intermediate rows before any
/// proposal is admitted to target verification.
pub fn materialize_draft_tokens(tokens: &[MxArray]) -> Result<Vec<i32>> {
    MxArray::eval_arrays_with_context(&tokens.iter().collect::<Vec<_>>(), "draft_tokens")?;
    tokens
        .iter()
        .map(|token| {
            let value = token.item_at_int32(0)?;
            if value < 0 {
                Err(Error::from_reason(
                    "Draft distribution has no positive probability mass",
                ))
            } else {
                Ok(value)
            }
        })
        .collect()
}

// Former host algorithm retained only as a microbenchmark baseline.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
pub fn sample_host_probs<R: Rng + ?Sized>(probs: &[f32], rng: &mut R) -> Result<i32> {
    let total: f64 = probs
        .iter()
        .filter(|p| p.is_finite() && **p > 0.0)
        .map(|&p| f64::from(p))
        .sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::from_reason(
            "Draft distribution has no positive probability mass",
        ));
    }
    let threshold = rng.random::<f64>() * total;
    let mut cumulative = 0.0;
    let mut last = None;
    for (index, &prob) in probs.iter().enumerate() {
        if !prob.is_finite() || prob <= 0.0 {
            continue;
        }
        cumulative += f64::from(prob);
        last = Some(index);
        if threshold < cumulative {
            return Ok(index as i32);
        }
    }
    last.map(|i| i as i32)
        .ok_or_else(|| Error::from_reason("Draft distribution has no sampleable token"))
}
