//! Math primitives, reference fallbacks, and backend dispatch for `qwen4_exp`.

mod cuda;
pub mod metal;

use crate::array::{DType, MxArray};
use crate::nn::Activations;
use napi::{Error, Result};

pub(super) use cuda::{
    cuda_moe_kquant, cuda_moe_nvfp4, cuda_moe_prefill, cuda_moe_routed_shared_few,
};
pub use metal::{
    QsaKernel, complete_gdn, dense_sym_nax, expert_tiles, prefill_indirect, qsa_attention,
    route_sort, routed_experts, routed_shared_experts, rows,
};
#[cfg(any(test, feature = "test-hooks"))]
pub use metal::{qsa_dispatch, qsa_fail_pipeline_probes, qsa_pipeline_threads};

/// The expert kernel a prompt window runs, chosen from the window's
/// assignment count and the model's expert count alone. Every slot group of
/// the window runs the window's kernel, whatever the slot bank's row count
/// or the group's size, so a window split over slot banks gives the bits of
/// the whole-bank run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertKernel {
    /// Sorted assignments through the fused NAX expert tiles.
    Tiles,
    /// Sorted assignments through MLX's gather matrix-vector kernel.
    Gather,
    /// Router-order assignments through the per-row GEMV.
    Rows,
}

impl ExpertKernel {
    pub fn for_window(rows: usize, experts: usize) -> Self {
        if experts > 0 && (256..=65536).contains(&rows) && rows / experts >= 4 {
            Self::Tiles
        } else if rows > 80 {
            Self::Gather
        } else {
            Self::Rows
        }
    }
}

pub fn combine_expert_rows(
    values: &MxArray,
    scores: &MxArray,
    inverse: Option<&MxArray>,
    top: usize,
) -> Result<MxArray> {
    let shape = values.shape()?;
    let tokens = shape[0] / top as i64;
    if let Some(inverse) = inverse
        && tokens > 8
        && let Some(out) = metal::sorted_combine(values, scores, inverse, top)?
    {
        return Ok(out);
    }
    let values = match inverse {
        Some(inverse) => values.take(inverse, 0)?,
        None => values.clone(),
    };
    values
        .reshape(&[1, tokens, top as i64, shape[1]])?
        .mul(&scores.reshape(&[1, tokens, top as i64, 1])?)?
        .sum(Some(&[2]), Some(false))
}

/// F32 recurrent state is retained across steps and speculative snapshots.
/// The shared Metal kernel writes a fresh state; it never mutates its input.
pub fn recurrent_step(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    decay: &MxArray,
    beta: &MxArray,
    state: &MxArray,
) -> Result<(MxArray, MxArray)> {
    let shape = q.shape()?;
    let [1, query_heads, 1, kd] = &*shape else {
        return Err(Error::from_reason(
            "Qwen4 recurrent query must have shape [1, heads, 1, key_dim]",
        ));
    };
    if *query_heads <= 0 || *kd <= 0 {
        return Err(Error::from_reason(
            "Qwen4 recurrent query heads and key dimension must be positive",
        ));
    }
    let (query_heads, kd) = (*query_heads, *kd);
    if kd >= 32 && kd % 32 == 0 && crate::engine::persistence::compiled_forward_backend_available()
    {
        let q = q.reshape(&[1, 1, query_heads, kd])?;
        let k = k.reshape(&[1, 1, query_heads, kd])?;
        let heads = state.shape_at(1)?;
        let v = v.reshape(&[1, 1, heads, -1])?;
        let decay = decay.reshape(&[1, 1, heads])?;
        let beta = beta.reshape(&[1, 1, heads])?;
        return metal::gated_delta_kernel(&q, &k, &v, &decay, &beta, state)?
            .ok_or_else(|| Error::from_reason("Qwen4 fused recurrent kernel failed"));
    }
    let repeats = state.shape_at(1)? / query_heads;
    recurrent_step_reference(
        &MxArray::tile(q, &[1, repeats as i32, 1, 1])?,
        &MxArray::tile(k, &[1, repeats as i32, 1, 1])?,
        v,
        decay,
        beta,
        state,
    )
}

pub fn recurrent_step_reference(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    decay: &MxArray,
    beta: &MxArray,
    state: &MxArray,
) -> Result<(MxArray, MxArray)> {
    let state = state.mul(decay)?;
    let memory = state.mul(k)?.sum(Some(&[-1]), Some(false))?;
    let delta = v.sub(&memory)?.mul(beta)?;
    let state = state.add(&delta.expand_dims(-1)?.mul(k)?)?;
    let out = state
        .mul(q)?
        .sum(Some(&[-1]), Some(false))?
        .expand_dims(1)?;
    Ok((out, state))
}

pub fn recurrent_sequence(
    q: &MxArray,
    k: &MxArray,
    v: &MxArray,
    decay: &MxArray,
    beta: &MxArray,
    state: &MxArray,
) -> Result<(MxArray, MxArray)> {
    let shape = q.shape()?;
    let (tokens, heads, kd) = (shape[1], shape[2], shape[3]);
    if kd >= 32 && kd % 32 == 0 && crate::engine::persistence::compiled_forward_backend_available()
    {
        return metal::gated_delta_kernel(q, k, v, decay, beta, state)?
            .ok_or_else(|| Error::from_reason("Qwen4 fused recurrent sequence failed"));
    }
    let repeats = state.shape()?[1] / heads;
    let q = MxArray::tile(q, &[1, 1, repeats as i32, 1])?;
    let k = MxArray::tile(k, &[1, 1, repeats as i32, 1])?;
    let heads = state.shape()?[1];
    let mut next = state.clone();
    let mut outputs = Vec::with_capacity(tokens as usize);
    for t in 0..tokens {
        let (out, s) = recurrent_step_reference(
            &q.slice_axis(1, t, t + 1)?.reshape(&[1, heads, 1, kd])?,
            &k.slice_axis(1, t, t + 1)?.reshape(&[1, heads, 1, kd])?,
            &v.slice_axis(1, t, t + 1)?.reshape(&[1, heads, -1])?,
            &decay.slice_axis(1, t, t + 1)?.reshape(&[1, heads, 1, 1])?,
            &beta.slice_axis(1, t, t + 1)?.reshape(&[1, heads, 1])?,
            &next,
        )?;
        outputs.push(out);
        next = s;
    }
    Ok((
        MxArray::concatenate_many(outputs.iter().collect(), Some(1))?,
        next,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_prepare(
    qkv: &MxArray,
    a: &MxArray,
    b: &MxArray,
    conv: &MxArray,
    state: &mut Option<MxArray>,
    scale: &MxArray,
    dt: &MxArray,
) -> Result<Option<[MxArray; 5]>> {
    let use_metal = crate::engine::persistence::compiled_forward_backend_available();
    let use_cuda = super::cuda_qwen4_fast_enabled();
    if !use_metal && !use_cuda {
        return Ok(None);
    }
    let old = match state {
        Some(s) => s.clone(),
        None => MxArray::zeros(&[3, qkv.shape_at(2)?], Some(DType::BFloat16))?,
    };
    // qwen4 semantics: L2-style norm (`mean_eps = false`) and FP32 `beta`
    // (`beta_input_dtype = false`), matching `math::l2` + `math::gdn_gates`.
    let prepared = crate::kernels::gdn::prepare(qkv, a, b, conv, &old, scale, dt, false, false)?;
    let Some([q, k, v, decay, beta, history]) = prepared else {
        return Ok(None);
    };
    *state = Some(history);
    Ok(Some([q, k, v, decay, beta]))
}

pub fn conv_sequence(
    x: &MxArray,
    weight: &MxArray,
    state: &mut Option<MxArray>,
    kernel: usize,
) -> Result<MxArray> {
    if kernel == 4
        && x.dtype()? == DType::BFloat16
        && weight.dtype()? == DType::Float32
        && crate::engine::persistence::compiled_forward_backend_available()
    {
        let old = match state {
            Some(s) => s.clone(),
            None => MxArray::zeros(&[3, x.shape_at(2)?], Some(x.dtype()?))?,
        };
        if let Some((out, history)) = metal::window_conv(x, &old, weight)? {
            MxArray::eval_arrays_with_context(&[&history], "qwen4::batch::conv_state")?;
            *state = Some(history);
            return Ok(out);
        }
    }
    conv_sequence_reference(x, weight, state, kernel)
}

pub fn conv_sequence_reference(
    x: &MxArray,
    weight: &MxArray,
    state: &mut Option<MxArray>,
    kernel: usize,
) -> Result<MxArray> {
    let shape = x.shape()?;
    let (tokens, width) = (shape[1], shape[2]);
    let keep = kernel as i64 - 1;
    let old = match state {
        Some(s) => s.clone(),
        None => MxArray::zeros(&[keep, width], Some(x.dtype()?))?,
    };
    let input = MxArray::concatenate(&old, &x.reshape(&[tokens, width])?, 0)?;
    let indices = MxArray::from_int32(
        &(0..tokens)
            .flat_map(|t| (0..kernel).map(move |j| t as i32 + j as i32))
            .collect::<Vec<_>>(),
        &[tokens * kernel as i64],
    )?;
    let selected = input
        .take(&indices, 0)?
        .reshape(&[tokens, kernel as i64, width])?
        .astype(DType::Float32)?;
    let weight = weight
        .reshape(&[width, kernel as i64])?
        .transpose(None)?
        .astype(DType::Float32)?;
    let out = selected
        .mul(&weight)?
        .sum(Some(&[1]), Some(false))?
        .astype(x.dtype()?)?
        .reshape(&[1, tokens, width])?;
    // A tiny history must not keep the entire prefill allocation alive.
    let next = input.slice_axis(0, tokens, tokens + keep)?.deep_copy()?;
    MxArray::eval_arrays_with_context(&[&next], "qwen4::batch::conv_state")?;
    *state = Some(next);
    Activations::silu(&out)
}

pub fn gdn_epilogue(
    out: &MxArray,
    z: &MxArray,
    weight: &MxArray,
    eps: f64,
) -> Result<Option<MxArray>> {
    if !crate::engine::persistence::compiled_forward_backend_available() {
        return Ok(None);
    }
    crate::kernels::qwen4::common::gdn_epilogue(out, z, weight, eps)
}

pub fn norm(x: &MxArray, w: &MxArray, group: usize, eps: f64, centered: bool) -> Result<MxArray> {
    if crate::engine::persistence::compiled_forward_backend_available() {
        return crate::kernels::qwen4::common::norm(x, w, group, eps, centered);
    }
    let shape = x.shape()?;
    let y = x.astype(DType::Float32)?.reshape(&[-1, group as i64])?;
    let y = y
        .div(
            &y.square()?
                .mean(Some(&[-1]), Some(true))?
                .add_scalar(eps)?
                .sqrt()?,
        )?
        .reshape(&shape)?;
    let w = w.astype(DType::Float32)?;
    let w = if centered { w.add_scalar(1.0)? } else { w };
    y.mul(&w)?.astype(x.dtype()?)
}

/// YaRN of a target past its native window: Splash
/// `rotaryInverseFrequencies` and the `attentionFactor` cos and sin take.
#[derive(Clone, Debug, PartialEq)]
pub struct Yarn {
    inverse: std::sync::Arc<[f32]>,
    factor: f32,
}

impl Yarn {
    /// `None` without YaRN.
    pub fn of(config: &super::config::Config) -> Result<Option<Self>> {
        let scaling = &config.rope_scaling;
        if !scaling.yarn() {
            return Ok(None);
        }
        let inverse = crate::nn::rope_scaling::rotary_inverse_frequencies(
            config.rope_theta() as f32,
            (config.rope_dims() / 2) as u32,
            scaling,
        )?;
        Ok(Some(Self {
            inverse: inverse.into(),
            factor: scaling.attention_factor(),
        }))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn from_parts(inverse: Vec<f32>, factor: f32) -> Self {
        Self {
            inverse: inverse.into(),
            factor,
        }
    }
}

/// `cos(angles)` and `sin(angles)` in f32, each times the YaRN attention
/// factor (Splash `target_rope_pair`), cast to `dtype`.
fn cos_sin(angles: &MxArray, yarn: Option<&Yarn>, dtype: DType) -> Result<(MxArray, MxArray)> {
    let (cos, sin) = (angles.cos()?, angles.sin()?);
    let (cos, sin) = match yarn {
        Some(yarn) => (
            cos.mul_scalar(f64::from(yarn.factor))?,
            sin.mul_scalar(f64::from(yarn.factor))?,
        ),
        None => (cos, sin),
    };
    Ok((cos.astype(dtype)?, sin.astype(dtype)?))
}

/// Chunked GPU `(cos, sin)` cache for 1D text RoPE: precomputes exact f64
/// `rotary_angles` + `cos_sin` for 256 contiguous positions at once (one tiny
/// 32 KB upload every 256 tokens instead of 96-144 uploads/verify), while
/// preserving 0-ULP bit-exact parity with `rotary_angles` + `cos_sin` across
/// all positions, strides, and YaRN configurations.
const ROPE_CHUNK_SIZE: usize = 256;

#[derive(Clone, PartialEq, Eq)]
struct YarnCacheKey {
    factor_bits: u32,
    inverse_hash: u64,
    inverse_bits: Box<[u32]>,
}

fn yarn_inverse_hash(inverse: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in inverse {
        hash ^= u64::from(v.to_bits());
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^= inverse.len() as u64;
    hash.wrapping_mul(0x0000_0100_0000_01b3)
}

impl YarnCacheKey {
    fn of(yarn: &Yarn) -> Self {
        let inverse_bits: Box<[u32]> = yarn.inverse.iter().map(|v| v.to_bits()).collect();
        Self {
            factor_bits: yarn.factor.to_bits(),
            inverse_hash: yarn_inverse_hash(&yarn.inverse),
            inverse_bits,
        }
    }

    fn matches(&self, factor_bits: u32, inverse_hash: u64, inverse: &[f32]) -> bool {
        self.factor_bits == factor_bits
            && self.inverse_hash == inverse_hash
            && self.inverse_bits.len() == inverse.len()
            && self
                .inverse_bits
                .iter()
                .zip(inverse.iter())
                .all(|(&bits, &v)| bits == v.to_bits())
    }
}

fn yarn_key_matches(cached: Option<&YarnCacheKey>, lookup: Option<(u32, u64, &[f32])>) -> bool {
    match (cached, lookup) {
        (None, None) => true,
        (Some(cached), Some((factor_bits, hash, inverse))) => {
            cached.matches(factor_bits, hash, inverse)
        }
        _ => false,
    }
}

#[derive(Clone, PartialEq, Eq)]
struct RopeChunkKey {
    chunk_id: usize,
    dims: usize,
    theta_bits: u64,
    dtype: i32,
    yarn: Option<YarnCacheKey>,
}

fn cached_1d_cos_sin_chunk(
    chunk_id: usize,
    dims: usize,
    theta: f64,
    dtype: DType,
    yarn: Option<&Yarn>,
) -> Result<(MxArray, MxArray)> {
    let theta_bits = theta.to_bits();
    let dtype_id = dtype as i32;
    let yarn_lookup = yarn.map(|y| {
        (
            y.factor.to_bits(),
            yarn_inverse_hash(&y.inverse),
            y.inverse.as_ref(),
        )
    });
    thread_local! {
        static CHUNK_CACHE: std::cell::RefCell<Vec<(RopeChunkKey, MxArray, MxArray)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    CHUNK_CACHE.with(|cache| {
        {
            let entries = cache.borrow();
            if let Some((_, cos, sin)) = entries.iter().find(|(k, _, _)| {
                k.chunk_id == chunk_id
                    && k.dims == dims
                    && k.theta_bits == theta_bits
                    && k.dtype == dtype_id
                    && yarn_key_matches(k.yarn.as_ref(), yarn_lookup)
            }) {
                return Ok((cos.clone(), sin.clone()));
            }
        }
        let half = dims / 2;
        let base = chunk_id * ROPE_CHUNK_SIZE;
        let mut angles = Vec::with_capacity(ROPE_CHUNK_SIZE * half);
        match yarn {
            Some(yarn) => {
                for offset in 0..ROPE_CHUNK_SIZE {
                    let pos = (base + offset) as f64;
                    for &inv in &yarn.inverse[..half] {
                        angles.push((pos * f64::from(inv)) as f32);
                    }
                }
            }
            None => {
                let inv_denoms: Vec<f64> = (0..half)
                    .map(|i| theta.powf((2 * i) as f64 / dims as f64))
                    .collect();
                for offset in 0..ROPE_CHUNK_SIZE {
                    let pos = (base + offset) as f64;
                    for &denom in &inv_denoms {
                        angles.push((pos / denom) as f32);
                    }
                }
            }
        }
        let angles = MxArray::from_float32(&angles, &[ROPE_CHUNK_SIZE as i64, half as i64])?;
        let (cos, sin) = cos_sin(&angles, yarn, dtype)?;
        let key = RopeChunkKey {
            chunk_id,
            dims,
            theta_bits,
            dtype: dtype_id,
            yarn: yarn.map(YarnCacheKey::of),
        };
        let mut entries = cache.borrow_mut();
        if entries.len() >= 8 {
            entries.remove(0);
        }
        entries.push((key, cos.clone(), sin.clone()));
        Ok((cos, sin))
    })
}

#[derive(Clone, PartialEq, Eq)]
struct MRopeRowKey {
    positions: [i64; 3],
    dims: usize,
    theta_bits: u64,
    sections: [usize; 3],
    interleaved: bool,
    dtype: i32,
    yarn: Option<YarnCacheKey>,
}

fn cached_mrope_cos_sin(
    positions: [i64; 3],
    dims: usize,
    theta: f64,
    sections: [usize; 3],
    interleaved: bool,
    dtype: DType,
    yarn: Option<&Yarn>,
) -> Result<(MxArray, MxArray)> {
    let half = dims as i64 / 2;
    if positions[0] == positions[1]
        && positions[1] == positions[2]
        && let Ok(pos) = usize::try_from(positions[0])
    {
        let chunk_id = pos / ROPE_CHUNK_SIZE;
        let offset = (pos % ROPE_CHUNK_SIZE) as i64;
        let (cos_chunk, sin_chunk) = cached_1d_cos_sin_chunk(chunk_id, dims, theta, dtype, yarn)?;
        let cos = cos_chunk
            .slice_axis(0, offset, offset + 1)?
            .reshape(&[half])?;
        let sin = sin_chunk
            .slice_axis(0, offset, offset + 1)?
            .reshape(&[half])?;
        return Ok((cos, sin));
    }
    let theta_bits = theta.to_bits();
    let dtype_id = dtype as i32;
    let yarn_lookup = yarn.map(|y| {
        (
            y.factor.to_bits(),
            yarn_inverse_hash(&y.inverse),
            y.inverse.as_ref(),
        )
    });
    thread_local! {
        static ROW_CACHE: std::cell::RefCell<Vec<(MRopeRowKey, MxArray, MxArray)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    ROW_CACHE.with(|cache| {
        {
            let entries = cache.borrow();
            if let Some((_, cos, sin)) = entries.iter().find(|(k, _, _)| {
                k.positions == positions
                    && k.dims == dims
                    && k.theta_bits == theta_bits
                    && k.sections == sections
                    && k.interleaved == interleaved
                    && k.dtype == dtype_id
                    && yarn_key_matches(k.yarn.as_ref(), yarn_lookup)
            }) {
                return Ok((cos.clone(), sin.clone()));
            }
        }
        let angles = rotary_angles(positions, dims, theta, sections, interleaved, yarn);
        let angles = MxArray::from_float32(&angles, &[half])?;
        let (cos, sin) = cos_sin(&angles, yarn, dtype)?;
        let key = MRopeRowKey {
            positions,
            dims,
            theta_bits,
            sections,
            interleaved,
            dtype: dtype_id,
            yarn: yarn.map(YarnCacheKey::of),
        };
        let mut entries = cache.borrow_mut();
        if entries.len() >= 64 {
            entries.remove(0);
        }
        entries.push((key, cos.clone(), sin.clone()));
        Ok((cos, sin))
    })
}

/// Split-half partial RoPE. Text positions coincide on the three MRoPE axes.
pub fn rope(
    x: &MxArray,
    position: usize,
    dims: usize,
    theta: f64,
    yarn: Option<&Yarn>,
) -> Result<MxArray> {
    if yarn.is_none()
        && let Some(out) = cuda::rope_fast(x, position, dims, theta)?
    {
        return Ok(out);
    }
    mrope(x, [position as i64; 3], dims, theta, [0; 3], true, yarn)
}

pub fn mrope(
    x: &MxArray,
    positions: [i64; 3],
    dims: usize,
    theta: f64,
    sections: [usize; 3],
    interleaved: bool,
    yarn: Option<&Yarn>,
) -> Result<MxArray> {
    let shape = x.shape()?;
    let (&width, axes) = shape
        .split_last()
        .ok_or_else(|| Error::from_reason("Qwen4 rotary input must have a feature dimension"))?;
    let axis = axes.len();
    let half = dims as i64 / 2;
    let (cos, sin) = cached_mrope_cos_sin(
        positions,
        dims,
        theta,
        sections,
        interleaved,
        x.dtype()?,
        yarn,
    )?;
    let a = x.slice_axis(axis, 0, half)?;
    let b = x.slice_axis(axis, half, dims as i64)?;
    let left = a.mul(&cos)?.sub(&b.mul(&sin)?)?;
    let right = b.mul(&cos)?.add(&a.mul(&sin)?)?;
    let tail = x.slice_axis(axis, dims as i64, width)?;
    MxArray::concatenate_many(vec![&left, &right, &tail], Some(-1))
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn rotary_angles_reference(
    positions: [i64; 3],
    dims: usize,
    theta: f64,
    sections: [usize; 3],
    interleaved: bool,
    yarn: Option<&Yarn>,
) -> Vec<f32> {
    rotary_angles(positions, dims, theta, sections, interleaved, yarn)
}

fn rotary_angles(
    positions: [i64; 3],
    dims: usize,
    theta: f64,
    sections: [usize; 3],
    interleaved: bool,
    yarn: Option<&Yarn>,
) -> Vec<f32> {
    let half = dims as i64 / 2;
    let angles: Vec<f32> = (0..half)
        .map(|i| {
            let j = i as usize;
            let axis = if interleaved {
                if j % 3 == 1 && j < sections[1] * 3 {
                    1
                } else if j % 3 == 2 && j < sections[2] * 3 {
                    2
                } else {
                    0
                }
            } else if j < sections[0] {
                0
            } else if j < sections[0] + sections[1] {
                1
            } else {
                2
            };
            match yarn {
                Some(yarn) => (positions[axis] as f64 * f64::from(yarn.inverse[j])) as f32,
                None => (positions[axis] as f64 / theta.powf((2 * i) as f64 / dims as f64)) as f32,
            }
        })
        .collect();
    angles
}

#[derive(PartialEq)]
pub struct RotaryKey {
    positions: Vec<[i64; 3]>,
    dims: usize,
    theta: u64,
    sections: [usize; 3],
    interleaved: bool,
    dtype: DType,
}

/// The attention and compressed-indexer tables of the windows one pass
/// holds: two per window, so a layer-major group of W windows keeps 2W.
/// These are temporary graph inputs, never part of an owner's persistent state.
pub struct RotaryWindowCache {
    pub tables: Vec<(RotaryKey, MxArray, MxArray)>,
    capacity: usize,
}

impl Default for RotaryWindowCache {
    fn default() -> Self {
        Self {
            tables: Vec::new(),
            capacity: 2,
        }
    }
}

impl RotaryWindowCache {
    pub fn clear(&mut self) {
        self.tables.clear();
        self.capacity = 2;
    }

    /// Hold the tables of `windows` windows for the pass that starts.
    pub fn reserve(&mut self, windows: usize) {
        self.capacity = 2 * windows.max(1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        x: &MxArray,
        positions: Vec<[i64; 3]>,
        dims: usize,
        theta: f64,
        sections: [usize; 3],
        interleaved: bool,
        yarn: Option<&Yarn>,
    ) -> Result<MxArray> {
        if yarn.is_none()
            && !positions.is_empty()
            && let Ok(first) = usize::try_from(positions[0][0])
            && positions
                .iter()
                .enumerate()
                .all(|(t, &p)| p == [positions[0][0] + t as i64; 3])
            && let Some(out) = cuda::rope_window_fast(x, first, positions.len(), dims, theta)?
        {
            return Ok(out);
        }
        let key = RotaryKey {
            positions,
            dims,
            theta: theta.to_bits(),
            sections,
            interleaved,
            dtype: x.dtype()?,
        };
        let (cos, sin) = self.tables(key, yarn)?;
        apply_rotary_window(x, dims, &cos, &sin)
    }

    /// Return `[count, dims / 2]` `(cos, sin)` tables in `dtype` directly from
    /// the rotary window cache (no dummy probe tensors or `apply_rotary_window`
    /// graph).
    #[allow(clippy::too_many_arguments)]
    pub fn cos_sin_tables(
        &mut self,
        positions: Vec<[i64; 3]>,
        dims: usize,
        theta: f64,
        sections: [usize; 3],
        interleaved: bool,
        yarn: Option<&Yarn>,
        dtype: DType,
    ) -> Result<(MxArray, MxArray)> {
        let count = positions.len() as i64;
        let half = (dims / 2) as i64;
        if count == 0 || half == 0 {
            let empty = MxArray::zeros(&[count, half], Some(dtype))?;
            return Ok((empty.clone(), empty));
        }
        let key = RotaryKey {
            positions,
            dims,
            theta: theta.to_bits(),
            sections,
            interleaved,
            dtype,
        };
        let (cos, sin) = self.tables(key, yarn)?;
        Ok((cos.reshape(&[count, half])?, sin.reshape(&[count, half])?))
    }

    /// The YaRN of a decoder is fixed for its life, so it is not in the key.
    fn tables(&mut self, key: RotaryKey, yarn: Option<&Yarn>) -> Result<(MxArray, MxArray)> {
        if let Some((_, cos, sin)) = self.tables.iter().find(|(old, _, _)| *old == key) {
            return Ok((cos.clone(), sin.clone()));
        }
        let (cos, sin) = rotary_tables(
            &key.positions,
            key.dims,
            f64::from_bits(key.theta),
            key.sections,
            key.interleaved,
            key.dtype,
            yarn,
        )?;
        if self.tables.len() >= self.capacity {
            self.tables.remove(0);
        }
        self.tables.push((key, cos.clone(), sin.clone()));
        Ok((cos, sin))
    }
}

/// Largest integer `n` such that every integer in `[-n, n]` is represented
/// with 0-ULP exactness in IEEE 754 `f32` (`2^24`).
const MAX_EXACT_F32_INT: u64 = 16_777_216;

#[derive(Clone, PartialEq, Eq)]
struct RopeInvFreqKey {
    dims: usize,
    theta_bits: u64,
    yarn: Option<YarnCacheKey>,
}

/// Cached GPU `[1, 1, 1, dims / 2]` F32 inverse-frequency tables split into
/// exact 12-bit Dekker limbs `(inv_h12, inv_m12, inv_lo)` so multiplying by an
/// integer position split into 12-bit `(pos_hi, pos_lo)` with `FastTwoSum`
/// achieves exact `f64 -> f32` rounding without needing GPU FP64 or fused FMA.
fn cached_gpu_inv_freq(
    dims: usize,
    theta: f64,
    yarn: Option<&Yarn>,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    let theta_bits = theta.to_bits();
    let yarn_lookup = yarn.map(|y| {
        (
            y.factor.to_bits(),
            yarn_inverse_hash(&y.inverse),
            y.inverse.as_ref(),
        )
    });
    thread_local! {
        static INV_FREQ_CACHE: std::cell::RefCell<
            Vec<(RopeInvFreqKey, MxArray, MxArray, Option<MxArray>)>,
        > = const { std::cell::RefCell::new(Vec::new()) };
    }
    INV_FREQ_CACHE.with(|cache| {
        {
            let entries = cache.borrow();
            if let Some((_, h12, m12, lo)) = entries.iter().find(|(k, _, _, _)| {
                k.dims == dims
                    && k.theta_bits == theta_bits
                    && yarn_key_matches(k.yarn.as_ref(), yarn_lookup)
            }) {
                return Ok((h12.clone(), m12.clone(), lo.clone()));
            }
        }
        let half = dims / 2;
        let split_12 = |v: f64| -> (f32, f64) {
            let truncated = f32::from_bits((v as f32).to_bits() & 0xFFFF_F000);
            (truncated, v - f64::from(truncated))
        };
        let mut h12_vals = Vec::with_capacity(half);
        let mut m12_vals = Vec::with_capacity(half);
        let mut lo_vals = if yarn.is_some() {
            Vec::new()
        } else {
            Vec::with_capacity(half)
        };
        match yarn {
            Some(yarn) => {
                for &inv_f32 in &yarn.inverse[..half] {
                    let (h12, rem) = split_12(f64::from(inv_f32));
                    h12_vals.push(h12);
                    m12_vals.push(rem as f32);
                }
            }
            None => {
                for j in 0..half {
                    let inv = 1.0 / theta.powf((2 * j) as f64 / dims as f64);
                    let (h12, r1) = split_12(inv);
                    let (m12, r2) = split_12(r1);
                    h12_vals.push(h12);
                    m12_vals.push(m12);
                    lo_vals.push(r2 as f32);
                }
            }
        }
        let inv_h12 = MxArray::from_float32(&h12_vals, &[1, 1, 1, half as i64])?;
        let inv_m12 = MxArray::from_float32(&m12_vals, &[1, 1, 1, half as i64])?;
        let inv_lo = if lo_vals.is_empty() {
            None
        } else {
            Some(MxArray::from_float32(&lo_vals, &[1, 1, 1, half as i64])?)
        };
        let key = RopeInvFreqKey {
            dims,
            theta_bits,
            yarn: yarn.map(YarnCacheKey::of),
        };
        let mut entries = cache.borrow_mut();
        if entries.len() >= 8 {
            entries.remove(0);
        }
        entries.push((key, inv_h12.clone(), inv_m12.clone(), inv_lo.clone()));
        Ok((inv_h12, inv_m12, inv_lo))
    })
}

fn uniform_1d_stride(positions: &[[i64; 3]]) -> Option<(i64, i64)> {
    let first = positions.first()?[0];
    if positions.len() == 1 {
        return Some((first, 1));
    }
    let stride = positions[1][0].checked_sub(first)?;
    if stride <= 0 {
        return None;
    }
    let ok = positions.iter().enumerate().all(|(k, &p)| {
        i64::try_from(k)
            .ok()
            .and_then(|ki| ki.checked_mul(stride))
            .and_then(|off| first.checked_add(off))
            == Some(p[0])
    });
    ok.then_some((first, stride))
}

fn can_gpu_f32_progression(p0: i64, stride: i64, count: usize) -> bool {
    if stride <= 0 || count == 0 {
        return false;
    }
    let Some(span) = (count as u64).checked_mul(stride as u64) else {
        return false;
    };
    let Some(bound) = p0.unsigned_abs().checked_add(span) else {
        return false;
    };
    bound <= MAX_EXACT_F32_INT
}

fn gpu_1d_cos_sin_progression(
    p0: i64,
    stride: i64,
    count: usize,
    dims: usize,
    theta: f64,
    dtype: DType,
    yarn: Option<&Yarn>,
) -> Result<(MxArray, MxArray)> {
    let mut pos_f = MxArray::arange(0.0, count as f64, None, Some(DType::Float32))?.reshape(&[
        1,
        1,
        count as i64,
        1,
    ])?;
    if stride != 1 {
        pos_f = pos_f.mul_scalar(stride as f64)?;
    }
    if p0 != 0 {
        pos_f = pos_f.add_scalar(p0 as f64)?;
    }
    let (inv_h12, inv_m12, inv_lo) = cached_gpu_inv_freq(dims, theta, yarn)?;
    // Split `pos_f` into exact 12-bit integer limbs (`pos_hi` multiple of 4096,
    // `pos_lo` in `[0, 4096)`). Each 12-bit × 12-bit F32 product is exact, and
    // FastTwoSum (`a = pos_hi * inv_h12`, `b = pos_lo * inv_h12`, `|a| >= |b|`
    // or `a == 0`) eliminates intermediate rounding before summing the tail.
    let pos_hi = pos_f
        .mul_scalar(1.0 / 4096.0)?
        .floor()?
        .mul_scalar(4096.0)?;
    let pos_lo = pos_f.sub(&pos_hi)?;
    let a = pos_hi.mul(&inv_h12)?;
    let b = pos_lo.mul(&inv_h12)?;
    let s = a.add(&b)?;
    let err = b.sub(&s.sub(&a)?)?;
    let mid = pos_hi.mul(&inv_m12)?.add(&pos_lo.mul(&inv_m12)?)?;
    let tail = match inv_lo {
        Some(ref lo) => mid.add(&pos_f.mul(lo)?)?,
        None => mid,
    };
    let angles = s.add(&err.add(&tail)?)?;
    cos_sin(&angles, yarn, dtype)
}

pub fn rotary_tables(
    positions: &[[i64; 3]],
    dims: usize,
    theta: f64,
    sections: [usize; 3],
    interleaved: bool,
    dtype: DType,
    yarn: Option<&Yarn>,
) -> Result<(MxArray, MxArray)> {
    let half_usize = dims / 2;
    let half = half_usize as i64;
    let count = positions.len();
    if count == 0 || half_usize == 0 {
        let empty = MxArray::zeros(&[1, 1, count as i64, half], Some(dtype))?;
        return Ok((empty.clone(), empty));
    }
    let gpu_rope =
        crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available();
    if positions.iter().all(|&p| p[0] == p[1] && p[1] == p[2]) {
        if positions.iter().all(|&p| p[0] >= 0) {
            let first = positions[0][0] as usize;
            let is_contiguous = positions
                .iter()
                .enumerate()
                .all(|(t, &p)| positions[0][0].checked_add(t as i64) == Some(p[0]));
            if is_contiguous {
                let start_chunk = first / ROPE_CHUNK_SIZE;
                let end_pos = first + count - 1;
                let end_chunk = end_pos / ROPE_CHUNK_SIZE;
                if start_chunk == end_chunk {
                    let offset = (first % ROPE_CHUNK_SIZE) as i64;
                    let (cos_chunk, sin_chunk) =
                        cached_1d_cos_sin_chunk(start_chunk, dims, theta, dtype, yarn)?;
                    let cos = cos_chunk
                        .slice_axis(0, offset, offset + count as i64)?
                        .reshape(&[1, 1, count as i64, half])?;
                    let sin = sin_chunk
                        .slice_axis(0, offset, offset + count as i64)?
                        .reshape(&[1, 1, count as i64, half])?;
                    return Ok((cos, sin));
                } else if end_chunk == start_chunk + 1 {
                    let offset = (first % ROPE_CHUNK_SIZE) as i64;
                    let first_len = ROPE_CHUNK_SIZE as i64 - offset;
                    let second_len = count as i64 - first_len;
                    let (cos0, sin0) =
                        cached_1d_cos_sin_chunk(start_chunk, dims, theta, dtype, yarn)?;
                    let (cos1, sin1) =
                        cached_1d_cos_sin_chunk(end_chunk, dims, theta, dtype, yarn)?;
                    let cos = MxArray::concatenate(
                        &cos0.slice_axis(0, offset, ROPE_CHUNK_SIZE as i64)?,
                        &cos1.slice_axis(0, 0, second_len)?,
                        0,
                    )?
                    .reshape(&[1, 1, count as i64, half])?;
                    let sin = MxArray::concatenate(
                        &sin0.slice_axis(0, offset, ROPE_CHUNK_SIZE as i64)?,
                        &sin1.slice_axis(0, 0, second_len)?,
                        0,
                    )?
                    .reshape(&[1, 1, count as i64, half])?;
                    return Ok((cos, sin));
                } else if gpu_rope && can_gpu_f32_progression(positions[0][0], 1, count) {
                    return gpu_1d_cos_sin_progression(
                        positions[0][0],
                        1,
                        count,
                        dims,
                        theta,
                        dtype,
                        yarn,
                    );
                }
            } else {
                // Non-contiguous 1D positions (e.g. speculative verify trees with
                // duplicate sibling depths `base + tree.depth[j]`, stride-4 inline
                // MTP block positions, or multi-lane batches): slice/gather directly
                // on GPU from cached 1D cos/sin chunks, or compute uniformly-strided
                // progressions directly on GPU via `arange * inv_freq`.
                let mut min_pos = usize::MAX;
                let mut max_pos = 0usize;
                for &p in positions {
                    let pos = p[0] as usize;
                    min_pos = min_pos.min(pos);
                    max_pos = max_pos.max(pos);
                }
                let start_chunk = min_pos / ROPE_CHUNK_SIZE;
                let end_chunk = max_pos / ROPE_CHUNK_SIZE;
                if start_chunk == end_chunk {
                    let (cos_chunk, sin_chunk) =
                        cached_1d_cos_sin_chunk(start_chunk, dims, theta, dtype, yarn)?;
                    let min_off = (min_pos % ROPE_CHUNK_SIZE) as i64;
                    let span = (max_pos - min_pos + 1) as i64;
                    let cos_win = cos_chunk.slice_axis(0, min_off, min_off + span)?;
                    let sin_win = sin_chunk.slice_axis(0, min_off, min_off + span)?;
                    let rel_idx: Vec<i32> = positions
                        .iter()
                        .map(|&p| (p[0] as usize - min_pos) as i32)
                        .collect();
                    let idx_arr = MxArray::from_int32(&rel_idx, &[count as i64])?;
                    let cos = cos_win
                        .take(&idx_arr, 0)?
                        .reshape(&[1, 1, count as i64, half])?;
                    let sin = sin_win
                        .take(&idx_arr, 0)?
                        .reshape(&[1, 1, count as i64, half])?;
                    return Ok((cos, sin));
                } else if end_chunk == start_chunk + 1 {
                    let (cos0, sin0) =
                        cached_1d_cos_sin_chunk(start_chunk, dims, theta, dtype, yarn)?;
                    let (cos1, sin1) =
                        cached_1d_cos_sin_chunk(end_chunk, dims, theta, dtype, yarn)?;
                    let min_off = (min_pos % ROPE_CHUNK_SIZE) as i64;
                    let max_off = (max_pos % ROPE_CHUNK_SIZE) as i64 + 1;
                    let cos_win = MxArray::concatenate(
                        &cos0.slice_axis(0, min_off, ROPE_CHUNK_SIZE as i64)?,
                        &cos1.slice_axis(0, 0, max_off)?,
                        0,
                    )?;
                    let sin_win = MxArray::concatenate(
                        &sin0.slice_axis(0, min_off, ROPE_CHUNK_SIZE as i64)?,
                        &sin1.slice_axis(0, 0, max_off)?,
                        0,
                    )?;
                    let rel_idx: Vec<i32> = positions
                        .iter()
                        .map(|&p| (p[0] as usize - min_pos) as i32)
                        .collect();
                    let idx_arr = MxArray::from_int32(&rel_idx, &[count as i64])?;
                    let cos = cos_win
                        .take(&idx_arr, 0)?
                        .reshape(&[1, 1, count as i64, half])?;
                    let sin = sin_win
                        .take(&idx_arr, 0)?
                        .reshape(&[1, 1, count as i64, half])?;
                    return Ok((cos, sin));
                } else if gpu_rope
                    && let Some((p0, stride)) = uniform_1d_stride(positions)
                    && can_gpu_f32_progression(p0, stride, count)
                {
                    return gpu_1d_cos_sin_progression(p0, stride, count, dims, theta, dtype, yarn);
                } else if count <= 32 {
                    let mut cos_rows = Vec::with_capacity(count);
                    let mut sin_rows = Vec::with_capacity(count);
                    for &p in positions {
                        let pos = p[0] as usize;
                        let chunk_id = pos / ROPE_CHUNK_SIZE;
                        let offset = (pos % ROPE_CHUNK_SIZE) as i64;
                        let (cos_c, sin_c) =
                            cached_1d_cos_sin_chunk(chunk_id, dims, theta, dtype, yarn)?;
                        cos_rows.push(cos_c.slice_axis(0, offset, offset + 1)?);
                        sin_rows.push(sin_c.slice_axis(0, offset, offset + 1)?);
                    }
                    let cos = MxArray::concatenate_many(cos_rows.iter().collect(), Some(0))?
                        .reshape(&[1, 1, count as i64, half])?;
                    let sin = MxArray::concatenate_many(sin_rows.iter().collect(), Some(0))?
                        .reshape(&[1, 1, count as i64, half])?;
                    return Ok((cos, sin));
                }
            }
        } else if gpu_rope
            && let Some((p0, stride)) = uniform_1d_stride(positions)
            && can_gpu_f32_progression(p0, stride, count)
        {
            return gpu_1d_cos_sin_progression(p0, stride, count, dims, theta, dtype, yarn);
        }
    }
    let axis_map: Vec<usize> = (0..half_usize)
        .map(|j| {
            if interleaved {
                if j % 3 == 1 && j < sections[1] * 3 {
                    1
                } else if j % 3 == 2 && j < sections[2] * 3 {
                    2
                } else {
                    0
                }
            } else if j < sections[0] {
                0
            } else if j < sections[0] + sections[1] {
                1
            } else {
                2
            }
        })
        .collect();
    let mut angles = Vec::with_capacity(count * half_usize);
    match yarn {
        Some(yarn) => {
            let inv = &yarn.inverse[..half_usize];
            for p in positions {
                for (&axis, &inv_j) in axis_map.iter().zip(inv.iter()) {
                    angles.push((p[axis] as f64 * f64::from(inv_j)) as f32);
                }
            }
        }
        None => {
            let denoms: Vec<f64> = (0..half_usize)
                .map(|j| theta.powf((2 * j) as f64 / dims as f64))
                .collect();
            for p in positions {
                for (&axis, &denom) in axis_map.iter().zip(denoms.iter()) {
                    angles.push((p[axis] as f64 / denom) as f32);
                }
            }
        }
    }
    let angles = MxArray::from_float32(&angles, &[1, 1, count as i64, half])?;
    cos_sin(&angles, yarn, dtype)
}

fn apply_rotary_window(x: &MxArray, dims: usize, cos: &MxArray, sin: &MxArray) -> Result<MxArray> {
    let shape = x.shape()?;
    if shape.len() != 4
        || shape[2] != cos.shape()?[2]
        || !dims.is_multiple_of(2)
        || dims as i64 > shape[3]
    {
        return Err(Error::from_reason("Qwen4 rotary window shape mismatch"));
    }
    let half = dims as i64 / 2;
    let a = x.slice_axis(3, 0, half)?;
    let b = x.slice_axis(3, half, dims as i64)?;
    let left = a.mul(cos)?.sub(&b.mul(sin)?)?;
    let right = b.mul(cos)?.add(&a.mul(sin)?)?;
    let tail = x.slice_axis(3, dims as i64, shape[3])?;
    MxArray::concatenate_many(vec![&left, &right, &tail], Some(-1))
}

pub fn l2(x: &MxArray) -> Result<MxArray> {
    let y = x.astype(DType::Float32)?;
    y.div(
        &y.square()?
            .sum(Some(&[-1]), Some(true))?
            .add_scalar(1e-6)?
            .sqrt()?,
    )?
    .astype(x.dtype()?)
}

fn conv_tap_indices(kernel: usize, dilation: usize) -> Result<MxArray> {
    thread_local! {
        static INDICES_CACHE: std::cell::RefCell<
            std::collections::HashMap<(usize, usize), MxArray>,
        > = std::cell::RefCell::new(std::collections::HashMap::new());
    }
    INDICES_CACHE.with(|cache| {
        if let Some(arr) = cache.borrow().get(&(kernel, dilation)) {
            return Ok(arr.clone());
        }
        let values: Vec<i32> = (0..kernel).map(|i| (i * dilation) as i32).collect();
        let arr = MxArray::from_int32(&values, &[kernel as i64])?;
        let mut map = cache.borrow_mut();
        if map.len() >= 16 {
            map.clear();
        }
        map.insert((kernel, dilation), arr.clone());
        Ok(arr)
    })
}

/// Stateful depthwise causal convolution. Unless `defer_state`, complete the
/// owned finite history before returning the lazy activation to its caller;
/// a deferred history must be completed before its frontier is published.
pub fn conv_with_completion(
    x: &MxArray,
    weight: &MxArray,
    state: &mut Option<MxArray>,
    kernel: usize,
    dilation: usize,
    defer_state: bool,
) -> Result<MxArray> {
    let width = x.shape()?.last().copied().ok_or_else(|| {
        Error::from_reason("Qwen4 convolution input must have a feature dimension")
    })?;
    let keep = (kernel - 1) * dilation;
    let old = match state {
        Some(s) => s.clone(),
        None => MxArray::zeros(&[keep as i64, width], Some(x.dtype()?))?,
    };
    let input = MxArray::concatenate(&old, &x.reshape(&[1, width])?, 0)?;
    let indices = conv_tap_indices(kernel, dilation)?;
    let selected = input.take(&indices, 0)?.astype(DType::Float32)?;
    let weights = weight
        .reshape(&[width, kernel as i64])?
        .transpose(None)?
        .astype(DType::Float32)?;
    let output = selected
        .mul(&weights)?
        .sum(Some(&[0]), Some(false))?
        .astype(x.dtype()?)?
        .reshape(&[1, 1, width])?;
    let next = input.slice_axis(0, 1, keep as i64 + 1)?.deep_copy()?;
    if !defer_state {
        MxArray::eval_arrays_with_context(&[&next], "qwen4::math::next")?;
    }
    *state = Some(next);
    Activations::silu(&output)
}

/// Dilated causal convolution over a PLE window. Keep the same tap order
/// and F32 products as the singleton operation, with an owned finite tail.
/// The tail stays lazy: it is a slice of an input the window's own output
/// materializes, so the next window or the route commit completes it
/// without reading any expert bank, and the token start does not drain
/// the GPU for a 10 KB copy.
pub fn conv_window(
    x: &MxArray,
    weight: &MxArray,
    state: &mut Option<MxArray>,
    kernel: usize,
    dilation: usize,
) -> Result<MxArray> {
    let shape = x.shape()?;
    let (tokens, width) = (shape[1], shape[2]);
    if tokens == 1 {
        return conv_with_completion(x, weight, state, kernel, dilation, true);
    }
    let keep = ((kernel - 1) * dilation) as i64;
    let old = match state {
        Some(s) => s.clone(),
        None => MxArray::zeros(&[keep, width], Some(x.dtype()?))?,
    };
    let input = MxArray::concatenate(&old, &x.reshape(&[tokens, width])?, 0)?;
    let ported = if kernel == 4
        && dilation == 3
        && width > 0
        && width <= 16384
        && width % 256 == 0
        && (9..=4096).contains(&tokens)
        && x.dtype()? == DType::BFloat16
        && weight.dtype()? == DType::Float32
        && crate::engine::persistence::compiled_forward_backend_available()
    {
        metal::prefill_ple_conv(&input, &weight.reshape(&[width, 4])?)?
    } else {
        None
    };
    let out = if let Some(out) = ported {
        out
    } else {
        let indices = (0..tokens)
            .flat_map(|t| (0..kernel).map(move |k| t as i32 + (k * dilation) as i32))
            .collect::<Vec<_>>();
        let selected = input
            .take(&MxArray::from_int32(&indices, &[indices.len() as i64])?, 0)?
            .reshape(&[tokens, kernel as i64, width])?
            .astype(DType::Float32)?;
        let weights = weight
            .reshape(&[width, kernel as i64])?
            .transpose(None)?
            .astype(DType::Float32)?;
        selected
            .mul(&weights)?
            .sum(Some(&[1]), Some(false))?
            .astype(x.dtype()?)?
            .reshape(&shape)?
    };
    *state = Some(input.slice_axis(0, tokens, tokens + keep)?.deep_copy()?);
    Activations::silu(&out)
}

/// Stateless dilated causal convolution over a `[1, T, W]` PLE slice against
/// `pre_state` (`[keep, W]`), without mutating or deep-copying the post-`T`
/// state tail. Used by batched speculative verify (`verify_lanes`) so
/// `commit_mtp(keep)` can rebuild the exact post-`keep` tail once.
pub(super) fn conv_window_stateless(
    x: &MxArray,
    weight: &MxArray,
    pre_state: Option<&MxArray>,
    kernel: usize,
    dilation: usize,
) -> Result<MxArray> {
    let shape = x.shape()?;
    let (tokens, width) = (shape[1], shape[2]);
    let keep = ((kernel - 1) * dilation) as i64;
    let old = match pre_state {
        Some(s) => s.clone(),
        None => MxArray::zeros(&[keep, width], Some(x.dtype()?))?,
    };
    let input = MxArray::concatenate(&old, &x.reshape(&[tokens, width])?, 0)?;
    let weights = weight
        .reshape(&[width, kernel as i64])?
        .transpose(None)?
        .astype(DType::Float32)?;
    let out = if tokens == 1 {
        let indices = conv_tap_indices(kernel, dilation)?;
        let selected = input.take(&indices, 0)?.astype(DType::Float32)?;
        selected
            .mul(&weights)?
            .sum(Some(&[0]), Some(false))?
            .astype(x.dtype()?)?
            .reshape(&[1, 1, width])?
    } else {
        let indices = (0..tokens)
            .flat_map(|t| (0..kernel).map(move |k| t as i32 + (k * dilation) as i32))
            .collect::<Vec<_>>();
        let selected = input
            .take(&MxArray::from_int32(&indices, &[indices.len() as i64])?, 0)?
            .reshape(&[tokens, kernel as i64, width])?
            .astype(DType::Float32)?;
        selected
            .mul(&weights)?
            .sum(Some(&[1]), Some(false))?
            .astype(x.dtype()?)?
            .reshape(&shape)?
    };
    Activations::silu(&out)
}

/// Tree-aware stateless dilated causal convolution over a `[1, T, W]` PLE
/// slice against `pre_state` (`[keep, W]`), following arbitrary `parent`
/// pointers (`parent[0] = -1`, `parent[j] < j`) without mutating `ple_conv`.
pub fn conv_window_stateless_tree(
    x: &MxArray,
    weight: &MxArray,
    pre_state: Option<&MxArray>,
    parent: &[i32],
    kernel: usize,
    dilation: usize,
) -> Result<MxArray> {
    let shape = x.shape()?;
    let (tokens, width) = (shape[1], shape[2]);
    if parent.len() != tokens as usize {
        return Err(Error::from_reason(format!(
            "Qwen4 tree PLE conv parent len {} != tokens {tokens}",
            parent.len()
        )));
    }
    let keep = ((kernel - 1) * dilation) as i64;
    let old = match pre_state {
        Some(s) => s.clone(),
        None => MxArray::zeros(&[keep, width], Some(x.dtype()?))?,
    };
    let input = MxArray::concatenate(&old, &x.reshape(&[tokens, width])?, 0)?;
    let weights = weight
        .reshape(&[width, kernel as i64])?
        .transpose(None)?
        .astype(DType::Float32)?;
    let step_back = |idx: i32| -> i32 {
        if idx >= 0 {
            parent[idx as usize]
        } else {
            idx - 1
        }
    };
    let back_d = |mut idx: i32| -> i32 {
        for _ in 0..dilation {
            idx = step_back(idx);
        }
        idx
    };
    let mut indices = Vec::with_capacity(tokens as usize * kernel);
    for i in 0..tokens as usize {
        let mut taps = vec![0i32; kernel];
        let mut cur = i as i32;
        for k in (0..kernel).rev() {
            let slot = cur + keep as i32;
            if slot < 0 || slot >= keep as i32 + tokens as i32 {
                return Err(Error::from_reason(format!(
                    "Qwen4 tree PLE conv tap {cur} out of bounds for keep={keep}, tokens={tokens}"
                )));
            }
            taps[k] = slot;
            if k > 0 {
                cur = back_d(cur);
            }
        }
        indices.extend(taps);
    }
    let selected = input
        .take(&MxArray::from_int32(&indices, &[indices.len() as i64])?, 0)?
        .reshape(&[tokens, kernel as i64, width])?
        .astype(DType::Float32)?;
    let out = selected
        .mul(&weights)?
        .sum(Some(&[1]), Some(false))?
        .astype(x.dtype()?)?
        .reshape(&shape)?;
    Activations::silu(&out)
}

/// Rebuild exact `[keep_len, W]` dilated-conv history after committing `keep`
/// rows (`0..=rows`) from `conv_in` (`[rows, W]`) onto `pre_state`.
pub fn advance_conv_history(
    pre_state: Option<&MxArray>,
    conv_in: &MxArray,
    keep: usize,
    kernel: usize,
    dilation: usize,
) -> Result<Option<MxArray>> {
    if keep == 0 {
        return Ok(pre_state.cloned());
    }
    let keep_len = ((kernel - 1) * dilation) as i64;
    let width = conv_in.shape_at(1)?;
    let old = match pre_state {
        Some(s) => s.clone(),
        None => MxArray::zeros(&[keep_len, width], Some(conv_in.dtype()?))?,
    };
    let accepted = conv_in.slice_axis(0, 0, keep as i64)?;
    let combined = MxArray::concatenate(&old, &accepted, 0)?;
    let next = combined
        .slice_axis(0, keep as i64, keep as i64 + keep_len)?
        .deep_copy()?;
    Ok(Some(next))
}

pub fn hash_ids(
    token: u32,
    previous: &[u32],
    eos: u32,
    ngram: usize,
    heads: usize,
    multipliers: &[u64],
    sizes: &[u64],
    offsets: &[u64],
) -> Result<Vec<u64>> {
    if multipliers.len() != ngram
        || sizes.len() != (ngram - 1) * heads
        || offsets.len() != sizes.len()
        || sizes.contains(&0)
    {
        return Err(Error::from_reason("Invalid PLE hash constants"));
    }
    let mut history = vec![token as u64];
    let mut stop = false;
    for back in 0..ngram - 1 {
        let v = previous.iter().rev().nth(back).copied().unwrap_or(eos);
        stop |= v == eos;
        history.push(if stop { eos } else { v } as u64);
    }
    let mut mixed = history[0].wrapping_mul(multipliers[0]);
    let mut ids = Vec::new();
    for n in 1..ngram {
        mixed ^= history[n].wrapping_mul(multipliers[n]);
        for h in 0..heads {
            let i = (n - 1) * heads + h;
            // The released constants keep products below i64::MAX. Reject bad
            // constants instead of silently changing signed remainder semantics.
            if mixed > i64::MAX as u64 {
                return Err(Error::from_reason("PLE hash product exceeds signed int64"));
            }
            ids.push(
                (mixed % sizes[i])
                    .checked_add(offsets[i])
                    .ok_or_else(|| Error::from_reason("PLE index overflow"))?,
            );
        }
    }
    Ok(ids)
}

pub fn singleton_routes(logits: &MxArray, top: usize) -> Result<Option<(MxArray, MxArray)>> {
    if let Some(routes) = cuda::singleton_routes(logits, top)? {
        return Ok(Some(routes));
    }
    metal::singleton_routes(logits, top)
}

pub fn prefill_routes(logits: &MxArray, top: usize) -> Result<Option<(MxArray, MxArray)>> {
    if let Some(routes) = cuda::prefill_routes(logits, top)? {
        return Ok(Some(routes));
    }
    metal::prefill_routes(logits, top)
}

pub fn gdn_gates(
    a: &MxArray,
    b: &MxArray,
    scale: &MxArray,
    dt: &MxArray,
) -> Result<(MxArray, MxArray)> {
    // Fallback consumers retain the original F32 gate arithmetic even when
    // complete GDN/preparation receives compact projection storage.
    let a = a.astype(DType::Float32)?;
    let b = b.astype(DType::Float32)?;
    if crate::engine::persistence::compiled_forward_backend_available() {
        return crate::kernels::qwen4::common::gdn_gates(&a, &b, scale, dt);
    }
    Ok((
        Activations::softplus(&a.add(dt)?)?.mul(scale)?.exp()?,
        Activations::sigmoid(&b)?,
    ))
}

pub fn swiglu(gate: &MxArray, up: &MxArray) -> Result<MxArray> {
    Activations::swiglu_compiled(gate, up)
}

pub fn attention_output(attention: &MxArray, projection: &MxArray) -> Result<MxArray> {
    let shape = attention.shape()?;
    let (tokens, heads, width) = (shape[2], shape[1], shape[3]);
    let gate = projection
        .slice_axis(3, width, 2 * width)?
        .reshape(&[1, tokens, heads * width])?;
    let value = attention
        .transpose(Some(&[0, 2, 1, 3]))?
        .reshape(&[1, tokens, heads * width])?;
    sigmoid_mul(&gate, &value)
}

/// mlx-vlm's batched QSA block choice (`select_from_projected`) for rows
/// `base..base + t`, from the rotated indexer queries `[1, heads, t, dim]` and
/// the rotated block keys `[blocks, dim]`. Returns the sorted `[1, t, topk]`
/// picks (-1 where unused) and the exclusive `[1, t]` query ends.
pub fn qsa_select(
    query: &MxArray,
    index_keys: &MxArray,
    base: usize,
    ratio: usize,
    topk: usize,
) -> Result<(MxArray, MxArray)> {
    let shape = query.shape()?;
    let (t, dim) = (shape[2], shape[3]);
    let blocks = index_keys.shape_at(0)?;
    let keys = index_keys
        .astype(DType::Float32)?
        .reshape(&[1, 1, blocks, dim])?
        .transpose(Some(&[0, 1, 3, 2]))?;
    let scores = query
        .astype(DType::Float32)?
        .matmul(&keys)?
        .maximum(&MxArray::scalar_float(0.0)?)?
        .sum(Some(&[1]), Some(false))?
        .div_scalar((dim as f64).sqrt())?;
    let complete: Vec<i32> = (0..t as usize)
        .map(|j| ((base + j + 1) / ratio) as i32)
        .collect();
    let complete = MxArray::from_int32(&complete, &[1, t, 1])?;
    let ids =
        MxArray::arange(0., blocks as f64, None, Some(DType::Int32))?.reshape(&[1, 1, blocks])?;
    let negative = MxArray::scalar_float(f64::NEG_INFINITY)?;
    let mut scores = ids.less(&complete)?.where_(&scores, &negative)?;
    let topk = topk as i64;
    if blocks < topk {
        scores = scores.pad(&[0, 0, 0, 0, 0, (topk - blocks) as i32], f64::NEG_INFINITY)?;
    }
    let width = blocks.max(topk);
    let selected = scores
        .argpartition(-(topk as i32), Some(-1))?
        .slice_axis(2, width - topk, width)?
        .astype(DType::Int32)?;
    let selected = selected
        .less(&complete)?
        .where_(&selected, &MxArray::scalar_int(-1)?)?
        .sort(Some(-1))?;
    let query_ends = MxArray::arange(
        (base + 1) as f64,
        (base + t as usize + 1) as f64,
        None,
        Some(DType::Int32),
    )?
    .reshape(&[1, t])?;
    Ok((selected, query_ends))
}

/// Vectorized flat-KV sparse QSA attention for non-Metal hosts (Windows CUDA
/// Phase 0; Phase 2 hook point: replace with fused `mlx_qwen4_qsa_attention_cuda`
/// once the CUDA kernel lands).
///
/// `q` is `[1, nh, t, hd]`, `keys`/`values` are `[1, kh, total_kv, hd]`,
/// `selected` is `[1, t, topk]` (sorted block ids with `-1` for unused picks),
/// and `query_ends` is `[1, t]` (exclusive end `base + j + 1`). Each query row
/// attends to all tokens in its selected complete blocks plus its incomplete
/// tail `[complete * block_size, query_end)`, matching `attention_projected`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_flat(
    q: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    selected: &MxArray,
    query_ends: &MxArray,
    base: usize,
    scale: f64,
    block_size: usize,
) -> Result<MxArray> {
    const Q_CHUNK: usize = 32;
    let q_shape = q.shape()?;
    let k_shape = keys.shape()?;
    let sel_shape = selected.shape()?;
    let (nh, t, hd) = (q_shape[1], q_shape[2] as usize, q_shape[3]);
    let kh = k_shape[1];
    let topk = sel_shape[2];
    let ratio = block_size.max(1);
    let ratio_i64 = ratio as i64;
    let tail_slots = ratio - 1;
    let s_len = topk * ratio_i64 + tail_slots as i64;

    let k_t = keys.squeeze(Some(&[0]))?.transpose(Some(&[1, 0, 2]))?;
    let v_t = values.squeeze(Some(&[0]))?.transpose(Some(&[1, 0, 2]))?;
    let zero = MxArray::scalar_int(0)?;
    let ratio_scalar = MxArray::scalar_int(ratio as i32)?;
    let block_offsets = MxArray::arange(0.0, ratio as f64, None, Some(DType::Int32))?
        .reshape(&[1, 1, ratio_i64])?;
    let tail_offsets = if tail_slots > 0 {
        Some(
            MxArray::arange(0.0, tail_slots as f64, None, Some(DType::Int32))?
                .reshape(&[1, tail_slots as i64])?,
        )
    } else {
        None
    };

    let mut chunks = Vec::with_capacity(t.div_ceil(Q_CHUNK));
    for start in (0..t).step_by(Q_CHUNK) {
        let len = Q_CHUNK.min(t - start);
        let c_len = len as i64;
        let sel_c = selected
            .slice_axis(1, start as i64, (start + len) as i64)?
            .squeeze(Some(&[0]))?;
        let block_valid = sel_c
            .greater_equal(&zero)?
            .expand_dims(-1)?
            .broadcast_to(&[c_len, topk, ratio_i64])?
            .reshape(&[c_len, topk * ratio_i64])?;
        let block_safe = sel_c.maximum(&zero)?;
        let block_toks_raw = block_safe
            .mul(&ratio_scalar)?
            .expand_dims(-1)?
            .add(&block_offsets)?
            .reshape(&[c_len, topk * ratio_i64])?;
        let block_toks = block_valid.where_(&block_toks_raw, &zero)?;

        let (tok_ids, valid) = if let Some(tail_off) = &tail_offsets {
            let ends_c = query_ends
                .slice_axis(1, start as i64, (start + len) as i64)?
                .squeeze(Some(&[0]))?
                .expand_dims(-1)?;
            let tail_starts: Vec<i32> = (start..start + len)
                .map(|j| (((base + j + 1) / ratio) * ratio) as i32)
                .collect();
            let tail_starts = MxArray::from_int32(&tail_starts, &[c_len, 1])?;
            let tail_toks_raw = tail_starts.add(tail_off)?;
            let tail_valid = tail_toks_raw.less(&ends_c)?;
            let tail_toks = tail_valid.where_(&tail_toks_raw, &zero)?;
            (
                MxArray::concatenate(&block_toks, &tail_toks, 1)?,
                MxArray::concatenate(&block_valid, &tail_valid, 1)?,
            )
        } else {
            (block_toks, block_valid)
        };

        let flat_ids = tok_ids.reshape(&[-1])?;
        let k_sel = k_t
            .take(&flat_ids, 0)?
            .reshape(&[c_len, s_len, kh, hd])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let v_sel = v_t
            .take(&flat_ids, 0)?
            .reshape(&[c_len, s_len, kh, hd])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let q_c = q
            .slice_axis(2, start as i64, (start + len) as i64)?
            .squeeze(Some(&[0]))?
            .transpose(Some(&[1, 0, 2]))?
            .expand_dims(2)?;
        let mask = valid.reshape(&[c_len, 1, 1, s_len])?;
        let out_c =
            crate::array::scaled_dot_product_attention(&q_c, &k_sel, &v_sel, scale, Some(&mask))?;
        let out_c = out_c
            .squeeze(Some(&[2]))?
            .transpose(Some(&[1, 0, 2]))?
            .expand_dims(0)?;
        chunks.push(out_c);
    }
    if chunks.len() == 1 {
        Ok(chunks.remove(0))
    } else {
        let out = MxArray::concatenate_many(chunks.iter().collect(), Some(2))?;
        debug_assert_eq!(out.shape_at(1).ok(), Some(nh));
        Ok(out)
    }
}

pub fn sigmoid_mul(gate: &MxArray, value: &MxArray) -> Result<MxArray> {
    Activations::sigmoid_mul_compiled(gate, value)
}
