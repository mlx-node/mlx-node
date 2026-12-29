use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::compiled::CompiledDraft;
use super::config::{DFlash2Config, DraftExecutionPolicy, RawConfig};
use super::layers::{DFlash2Attention, DFlash2Layer, DFlash2Mlp, GroupedDynamicCausalConv};
use super::selector::CandidateSelector;
use super::{DFlash2Model, DFlash2TargetShape};
use crate::array::{DType, MxArray};
use crate::models::quant_dispatch::{
    KQuantLayout, PerLayerMode, PerLayerQuant, QlBuildSpec, QlTiling,
    build_fractional_q4_linear_tiled64, build_modelopt_nvfp4_linear, build_ql,
    ensure_dense_weight_floating, is_fractional_q4_config, is_modelopt_nvfp4_config,
    kquant_tileable, kquant_tiled_enabled, mode_to_str, normalize_per_layer_key,
};
use crate::models::quantized_linear::{
    LinearProj, Nvfp4OuterScalePolicy, QuantizedLinear, release_tiled_kquant_sources,
};
use crate::nn::{Embedding, Linear, RMSNorm, RoPE};
use crate::utils::safetensors::{
    SafeTensorDType, SafeTensorsFile, TensorInfo, checkpoint_safetensors_files,
    load_safetensors_lazy,
};

pub const MASK_EMBEDDING_KEY: &str = "mask_embedding";

/// Promote a settled (or lazy) array from CUDA pinned-host memory (`device == -1`)
/// into CUDA device memory (`device >= 0`). No-op on Metal/CPU or arrays already on GPU.
fn promote_cuda_device(mut array: MxArray) -> Result<MxArray> {
    array.promote_cuda_device()?;
    Ok(array)
}

impl DFlash2Model {
    /// Promote every DFlash2 weight, norm, conv base kernel, mask embedding,
    /// and selector codebook/projection into CUDA device memory in ONE batched
    /// H2D stream sync (instead of 100+ serial `promote_cuda_device` syncs).
    /// No-op on Metal/CPU or when arrays are already GPU-resident.
    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut refs: Vec<&mut MxArray> = Vec::with_capacity(self.layers.len() * 24 + 24);
        self.fc.collect_cuda_device_arrays(&mut refs);
        refs.push(self.hidden_norm.weight_mut());
        refs.push(self.norm.weight_mut());
        if let Some(ref mut mask) = self.mask_embedding {
            refs.push(mask);
        }
        if let Some(ref mut kv) = self.context_kv {
            kv.collect_cuda_device_arrays(&mut refs);
        }
        for layer in &mut self.layers {
            refs.push(layer.input_norm.weight_mut());
            refs.push(layer.post_attention_norm.weight_mut());
            refs.push(layer.attention.q_norm.weight_mut());
            refs.push(layer.attention.k_norm.weight_mut());
            if let Some(ref mut qkv) = layer.attention.qkv_proj {
                qkv.collect_cuda_device_arrays(&mut refs);
            } else {
                layer.attention.q_proj.collect_cuda_device_arrays(&mut refs);
                layer.attention.k_proj.collect_cuda_device_arrays(&mut refs);
                layer.attention.v_proj.collect_cuda_device_arrays(&mut refs);
            }
            layer.attention.o_proj.collect_cuda_device_arrays(&mut refs);
            refs.push(&mut layer.attention_conv.base_kernel);
            layer
                .attention_conv
                .kernel_projection
                .collect_cuda_device_arrays(&mut refs);
            if let Some((ref mut gate_up, _)) = layer.mlp.gate_up {
                gate_up.collect_cuda_device_arrays(&mut refs);
            } else {
                layer.mlp.gate_proj.collect_cuda_device_arrays(&mut refs);
                layer.mlp.up_proj.collect_cuda_device_arrays(&mut refs);
            }
            layer.mlp.down_proj.collect_cuda_device_arrays(&mut refs);
            refs.push(&mut layer.mlp_conv.base_kernel);
            layer
                .mlp_conv
                .kernel_projection
                .collect_cuda_device_arrays(&mut refs);
        }
        self.selector
            .predecessor_codebook
            .collect_cuda_device_arrays(&mut refs);
        self.selector
            .successor_codebook
            .collect_cuda_device_arrays(&mut refs);
        self.selector
            .hidden_projection
            .collect_cuda_device_arrays(&mut refs);

        let promoted = MxArray::promote_cuda_device_batch(&mut refs)?;
        if promoted > 0 {
            self.fc.refresh_after_cuda_promote()?;
            if let Some(ref mut kv) = self.context_kv {
                kv.refresh_after_cuda_promote()?;
            }
            for layer in &mut self.layers {
                if let Some(ref mut qkv) = layer.attention.qkv_proj {
                    qkv.refresh_after_cuda_promote()?;
                    let q_rows = layer.attention.num_heads * layer.attention.head_dim;
                    let kv_rows = layer.attention.num_kv_heads * layer.attention.head_dim;
                    layer.attention.q_proj = qkv.slice_rows(0, q_rows)?;
                    layer.attention.k_proj = qkv.slice_rows(q_rows, q_rows + kv_rows)?;
                    layer.attention.v_proj =
                        qkv.slice_rows(q_rows + kv_rows, q_rows + 2 * kv_rows)?;
                } else {
                    layer.attention.q_proj.refresh_after_cuda_promote()?;
                    layer.attention.k_proj.refresh_after_cuda_promote()?;
                    layer.attention.v_proj.refresh_after_cuda_promote()?;
                }
                layer.attention.o_proj.refresh_after_cuda_promote()?;
                layer
                    .attention_conv
                    .kernel_projection
                    .refresh_after_cuda_promote()?;
                if let Some((ref mut gate_up, split)) = layer.mlp.gate_up {
                    gate_up.refresh_after_cuda_promote()?;
                    let total = gate_up.packed_out_features()?;
                    layer.mlp.gate_proj = gate_up.slice_rows(0, split)?;
                    layer.mlp.up_proj = gate_up.slice_rows(split, total)?;
                } else {
                    layer.mlp.gate_proj.refresh_after_cuda_promote()?;
                    layer.mlp.up_proj.refresh_after_cuda_promote()?;
                }
                layer.mlp.down_proj.refresh_after_cuda_promote()?;
                layer
                    .mlp_conv
                    .kernel_projection
                    .refresh_after_cuda_promote()?;
            }
            self.selector
                .hidden_projection
                .refresh_after_cuda_promote()?;
        }

        let mut swiglu_pairs: Vec<(&QuantizedLinear, MxArray)> = Vec::new();
        for layer in &self.layers {
            if let Some((LinearProj::Quantized(gu), _)) = layer.mlp.gate_up.as_ref()
                && let Some(pair) = gu.prepare_nvfp4_swiglu_outer_scales_2_lazy()?
            {
                swiglu_pairs.push((gu, pair));
            }
        }
        if !swiglu_pairs.is_empty() {
            let refs: Vec<&MxArray> = swiglu_pairs.iter().map(|(_, p)| p).collect();
            MxArray::eval_arrays_with_context(&refs, "dflash2_nvfp4_swiglu_outer_scales")?;
            for (gu, pair) in swiglu_pairs {
                gu.set_nvfp4_swiglu_outer_scales_2(pair);
            }
        }
        Ok(promoted)
    }
}

fn required(params: &mut HashMap<String, MxArray>, key: &str, shape: &[i64]) -> Result<MxArray> {
    let value = params
        .remove(key)
        .ok_or_else(|| Error::from_reason(format!("DFlash2 checkpoint is missing '{key}'")))?;
    validate_tensor(&value, key, shape)?;
    Ok(value)
}

fn validate_tensor(value: &MxArray, key: &str, shape: &[i64]) -> Result<()> {
    if value.shape()?.as_ref() != shape {
        return Err(Error::from_reason(format!(
            "DFlash2 tensor '{key}' has shape {:?}, expected {shape:?}",
            value.shape()?.as_ref()
        )));
    }
    let actual = value.dtype()?;
    if !matches!(actual, DType::Float16 | DType::BFloat16 | DType::Float32) {
        return Err(Error::from_reason(format!(
            "DFlash2 tensor '{key}' has dtype {actual:?}, expected floating point"
        )));
    }
    Ok(())
}

/// The published DFlash2 companion ships bf16. Its dense projections load as
/// affine Q4/group64: against bf16 and Q8 it kept teacher-forced acceptance
/// within noise and gave the lowest decode time per committed token. On a
/// Metal host the packed arrays are then tiled into the K-quant `a4g64@t64`
/// contract (same codes, same bf16 scale and bias per group), so a decode
/// block's 8 rows take the tensor-op `qmm_m8_nax_t64` kernel instead of
/// MLX's per-row affine `qmv` (which read the weights once per row: ~2.2x
/// the bandwidth floor at M = 8). The draft reuses the target output head.
/// A change of draft precision moves proposals and verify grouping, so it
/// can change the transcript even though the target verifies every emitted
/// token.
const DRAFT_GROUP_SIZE: i32 = 64;
const DRAFT_BITS: i32 = 4;

/// Affine-quantize a floating `[out, in]` weight, returning MLX's packed
/// `(weight, scales, biases)` triple consumed by `quantized_matmul`.
fn quantize_affine(
    weight: &MxArray,
    group_size: i32,
    bits: i32,
) -> Result<(MxArray, MxArray, MxArray)> {
    let mut out_q = std::ptr::null_mut();
    let mut out_s = std::ptr::null_mut();
    let mut out_b = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_quantize(
            weight.as_raw_ptr(),
            group_size,
            bits,
            c"affine".as_ptr(),
            &mut out_q,
            &mut out_s,
            &mut out_b,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_quantize(affine) failed on a DFlash2 draft weight",
        ));
    }
    let packed = MxArray::from_handle(out_q, "dflash2 quantized weight")?;
    let scales = MxArray::from_handle(out_s, "dflash2 quantization scales")?;
    let biases = MxArray::from_handle(out_b, "dflash2 quantization biases")?;
    // mlx_quantize outputs are lazy: left unevaluated they pin the dense bf16
    // source in the graph until the first draft forward, so residency sizing
    // would run against ~3.6 GB of still-live dense weights and the first
    // proposal would pay the whole quantize cost. Evaluating here releases
    // each dense source when the caller drops it.
    packed.eval();
    scales.eval();
    biases.eval();
    let packed = promote_cuda_device(packed)?;
    let scales = promote_cuda_device(scales)?;
    let biases = promote_cuda_device(biases)?;
    Ok((packed, scales, biases))
}

/// Quantize a floating `[out, in]` weight to affine Q4/group64 as a
/// `QuantizedLinear`, tiled into the `a4g64@t64` K-quant contract when this
/// host runs the `_t64` kernels ([`QuantizedLinear::tile_kquant_layout_any_shape`]:
/// the draft's widths were gated on their own numbers, not the generic
/// affine shape rule; the row-major arrays are released). The shape must be tileable
/// (`N % 64 == 0`, `K % 256 == 0`) on every host: an odd draft geometry
/// fails here rather than silently taking a slower layout.
pub fn quantize_draft_weight(weight: &MxArray, name: &str) -> Result<QuantizedLinear> {
    use crate::models::quant_dispatch::{kquant_tileable, kquant_tiled_enabled};
    let shape = weight.shape()?;
    let (rows, k) = (shape[0], shape[1]);
    if !kquant_tileable(rows, k) {
        return Err(Error::from_reason(format!(
            "DFlash2 draft projection '{name}' is [{rows}, {k}]; the a{DRAFT_BITS}g{DRAFT_GROUP_SIZE} \
             Tiled64 layout needs N % 64 == 0 and K % 256 == 0"
        )));
    }
    let (packed, scales, biases) = quantize_affine(weight, DRAFT_GROUP_SIZE, DRAFT_BITS)?;
    let mut linear = QuantizedLinear::new(
        packed,
        scales,
        Some(biases),
        None,
        DRAFT_GROUP_SIZE,
        DRAFT_BITS,
        "affine".to_string(),
    );
    if kquant_tiled_enabled() && !linear.tile_kquant_layout_any_shape()? {
        return Err(Error::from_reason(format!(
            "DFlash2 draft projection '{name}' [{rows}, {k}] did not tile"
        )));
    }
    Ok(linear)
}

/// Builds a draft projection as affine Q4/group64. `savings` accumulates
/// `dense − resident` bytes so the loader can report true residency rather
/// than the bf16 file size.
pub fn draft_linear(
    params: &mut HashMap<String, MxArray>,
    prefix: &str,
    input: usize,
    output: usize,
    savings: &mut u64,
) -> Result<LinearProj> {
    let key = format!("{prefix}.weight");
    let weight = required(params, &key, &[output as i64, input as i64])?;
    let linear = quantize_draft_weight(&weight, &key)?;
    let resident = linear.get_weight().nbytes() as u64
        + linear.get_scales().nbytes() as u64
        + linear.get_biases().map_or(0, |b| b.nbytes() as u64);
    *savings += (weight.nbytes() as u64).saturating_sub(resident);
    Ok(LinearProj::Quantized(linear))
}

pub fn dense_linear(
    params: &mut HashMap<String, MxArray>,
    prefix: &str,
    input: usize,
    output: usize,
) -> Result<LinearProj> {
    let weight = promote_cuda_device(required(
        params,
        &format!("{prefix}.weight"),
        &[output as i64, input as i64],
    )?)?;
    Ok(LinearProj::Standard(Linear::from_weights(&weight, None)?))
}

fn norm(
    params: &mut HashMap<String, MxArray>,
    key: &str,
    size: usize,
    eps: f64,
) -> Result<RMSNorm> {
    let weight = required(params, key, &[size as i64])?;
    RMSNorm::from_weight(&weight, Some(eps))
}

fn codebook(
    params: &mut HashMap<String, MxArray>,
    key: &str,
    vocab: usize,
    rank: usize,
    top_k: usize,
) -> Result<Embedding> {
    let raw = required(params, key, &[vocab as i64, rank as i64])?;
    let weight = if crate::accelerator::cuda_ops_available()
        && rank == 256
        && top_k == 16
        && raw.dtype()? != DType::BFloat16
    {
        raw.astype(DType::BFloat16)?
    } else {
        raw
    };
    let mut embedding = Embedding::new_uninitialized(vocab as u32, rank as u32)?;
    embedding.load_weight(&weight)?;
    Ok(embedding)
}

/// Maximum element count (`vocab * rank`) of a GGUF packed Q8_0 selector
/// codebook promoted to dense BF16 at load time on Metal (covers `[202048, 256]`
/// = `51.7M` elems = ~103 MiB BF16 each, ~+96 MiB net over packed Q8_0).
const MAX_DENSE_SELECTOR_CODEBOOK_ELEMS: u64 = 64_000_000;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_DENSE_SELECTOR_CODEBOOKS_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_dense_selector_codebooks_override<T>(
    override_val: Option<bool>,
    f: impl FnOnce() -> T,
) -> T {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_DENSE_SELECTOR_CODEBOOKS_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_DENSE_SELECTOR_CODEBOOKS_OVERRIDE.with(|c| c.replace(override_val));
    let _guard = Guard(prev);
    f()
}

fn dense_selector_codebooks_enabled(rank: usize, top_k: usize) -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(ov) = TEST_DENSE_SELECTOR_CODEBOOKS_OVERRIDE.with(std::cell::Cell::get) {
        return ov;
    }
    let backend_supports = cfg!(target_os = "macos")
        || (crate::accelerator::cuda_ops_available() && rank == 256 && top_k == 16);
    backend_supports
        && !matches!(
            std::env::var("MLX_DFLASH2_DENSE_SELECTOR_CODEBOOKS")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        )
}

fn codebook_or_packed(
    params: &mut HashMap<String, MxArray>,
    key: &str,
    vocab: usize,
    rank: usize,
    top_k: usize,
    default_plq: Option<(PerLayerQuant, &HashMap<String, PerLayerQuant>)>,
) -> Result<Embedding> {
    let scales_key = format!("{key}.scales");
    if let Some((fallback_plq, overrides)) = default_plq
        && params.contains_key(&scales_key)
    {
        let weight = params.remove(key).ok_or_else(|| {
            Error::from_reason(format!(
                "DFlash2 codebook '{key}' has '{scales_key}' but is missing packed weights"
            ))
        })?;
        let scales = params.remove(&scales_key).ok_or_else(|| {
            Error::from_reason(format!("DFlash2 codebook missing '{scales_key}'"))
        })?;
        let biases = params.remove(&format!("{key}.biases"));
        let draft_fallback = resolve_gguf_draft_plq("fc", overrides, fallback_plq);
        let mut plq = resolve_gguf_draft_plq(key, overrides, draft_fallback);
        let scales_is_float = matches!(
            scales.dtype()?,
            DType::Float16 | DType::BFloat16 | DType::Float32
        );
        if scales_is_float {
            plq.mode = PerLayerMode::Affine;
        }
        let group_size = if rank > 0 && scales.shape_at(1)? > 0 {
            let g = (rank as i64 / scales.shape_at(1)?) as i32;
            if g > 0 { g } else { plq.group_size }
        } else {
            plq.group_size
        };
        let bits = if rank > 0 && weight.shape_at(1)? > 0 {
            let b = ((weight.shape_at(1)? * 32) / rank as i64) as i32;
            if matches!(b, 2 | 3 | 4 | 5 | 6 | 8) {
                b
            } else {
                plq.bits
            }
        } else {
            plq.bits
        };
        // On Metal, dequantize modest-sized packed Q8_0 selector codebooks once at
        // load time to dense BF16 (exact FP32 scale*code -> BF16 parity with
        // `dequantize_sym_q8_g32`) so `CandidateSelector::has_dense_codebooks()`
        // returns `true` and unlocks the 1-kernel fused `dflash2_selector_edges`
        // Metal primitive with 0-budget bindings instead of ~24 fallback ops +
        // 2x 51.7M `take` CB splits every decode cycle. Opt-out via
        // `MLX_DFLASH2_DENSE_SELECTOR_CODEBOOKS=0`.
        let num_elems = (vocab as u64).saturating_mul(rank as u64);
        if dense_selector_codebooks_enabled(rank, top_k)
            && plq.mode == PerLayerMode::Affine
            && bits == 8
            && group_size == 32
            && weight.dtype()? == DType::Uint32
            && vocab > 0
            && rank > 0
            && rank.is_multiple_of(32)
            && weight.shape_at(1)? * 4 == rank as i64
            && scales.shape_at(1)? * 32 == rank as i64
            && num_elems <= MAX_DENSE_SELECTOR_CODEBOOK_ELEMS
        {
            let s_f32 = if scales.dtype()? == DType::Float32 {
                scales.clone()
            } else {
                scales.astype(DType::Float32)?
            };
            let b_f32 = match biases.as_ref() {
                Some(b) if b.dtype()? == DType::Float32 => b.clone(),
                Some(b) => b.astype(DType::Float32)?,
                None => s_f32.mul_scalar(-128.0)?.astype(DType::Float32)?,
            };
            let handle = unsafe {
                sys::mlx_dequantize(
                    weight.as_raw_ptr(),
                    s_f32.as_raw_ptr(),
                    b_f32.as_raw_ptr(),
                    group_size,
                    bits,
                    -1,
                    c"affine".as_ptr(),
                )
            };
            let dense = MxArray::from_handle(handle, "dflash2_dense_selector_codebook")?
                .astype(DType::BFloat16)?;
            // Evaluate immediately so the packed Q8_0 source and transient FP32
            // intermediate release before loading the second codebook.
            dense.eval();
            let mut embedding = Embedding::new_uninitialized(vocab as u32, rank as u32)?;
            embedding.load_weight(&dense)?;
            return Ok(embedding);
        }
        // Keep symmetric Q8_0 (`bits=8, group_size=32, mode="affine"`) with
        // `biases = None` so `Embedding::forward` uses native `dequantize_sym_q8_g32`
        // directly on the ~112 gathered rows without materializing a 207 MB BF16 table
        // or a redundant `.biases` bank. Synthesize biases only for Q4_0.
        let biases = if biases.is_none() && plq.mode == PerLayerMode::Affine && bits == 4 {
            Some(scales.mul_scalar(-8.0)?)
        } else {
            biases
        };
        let mut embedding = Embedding::new_uninitialized(vocab as u32, rank as u32)?;
        embedding.load_quantized_packed(
            &weight,
            &scales,
            biases.as_ref(),
            group_size,
            bits,
            mode_to_str(plq.mode),
        )?;
        embedding.set_packed_output_dtype(DType::BFloat16);
        return Ok(embedding);
    }
    codebook(params, key, vocab, rank, top_k)
}

fn grouped_conv(
    params: &mut HashMap<String, MxArray>,
    base: &str,
    name: &str,
    config: &DFlash2Config,
    savings: &mut u64,
) -> Result<GroupedDynamicCausalConv> {
    let hidden = config.hidden_size;
    let groups = hidden / config.conv_group_size;
    Ok(GroupedDynamicCausalConv {
        base_kernel: promote_cuda_device(required(
            params,
            &format!("{base}.{name}.base_kernel"),
            &[2, config.conv_kernel_size as i64, hidden as i64],
        )?)?,
        kernel_projection: draft_linear(
            params,
            &format!("{base}.{name}.kernel_projection"),
            hidden,
            2 * config.conv_kernel_size * groups,
            savings,
        )?,
        kernel_size: config.conv_kernel_size,
        group_size: config.conv_group_size,
    })
}

#[allow(dead_code)]
pub fn resolve_safetensors(path: &Path) -> Result<PathBuf> {
    if path.join("model.safetensors").is_file() {
        return Ok(path.join("model.safetensors"));
    }
    Err(Error::from_reason(format!(
        "DFlash2 checkpoint {} is missing model.safetensors",
        path.display()
    )))
}

fn resolve_safetensors_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.join("model.safetensors").is_file() {
        return Ok(vec![path.join("model.safetensors")]);
    }
    let shards: Vec<PathBuf> = checkpoint_safetensors_files(path)?
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n != "mask_embedding.safetensors")
        })
        .collect();
    if shards.is_empty() {
        return Err(Error::from_reason(format!(
            "DFlash2 checkpoint {} is missing model.safetensors",
            path.display()
        )));
    }
    Ok(shards)
}

fn load_safetensors_dir(files: &[PathBuf]) -> Result<HashMap<String, MxArray>> {
    if files.len() == 1 {
        return load_safetensors_lazy(&files[0]);
    }
    let mut merged = HashMap::new();
    for file in files {
        let shard = load_safetensors_lazy(file)?;
        for (key, value) in shard {
            if merged.insert(key.clone(), value).is_some() {
                return Err(Error::from_reason(format!(
                    "DFlash2 checkpoint defines duplicate tensor '{key}' across shards"
                )));
            }
        }
    }
    Ok(merged)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftWeightFormat {
    DenseBf16,
    FractionalQ4,
    ModelOptNvfp4,
    GgufPacked,
}

fn expected_linear_projections(config: &DFlash2Config) -> Vec<(String, usize, usize)> {
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let q_out = config.num_attention_heads * config.head_dim;
    let kv_out = config.num_key_value_heads * config.head_dim;
    let groups = hidden / config.conv_group_size;
    let conv_out = 2 * config.conv_kernel_size * groups;
    let mut projs = Vec::with_capacity(2 + config.num_hidden_layers * 9);
    projs.push((
        "fc".to_string(),
        hidden * config.target_layers.len(),
        hidden,
    ));
    for index in 0..config.num_hidden_layers {
        let base = format!("layers.{index}");
        let attn = format!("{base}.self_attn");
        projs.extend([
            (format!("{attn}.q_proj"), hidden, q_out),
            (format!("{attn}.k_proj"), hidden, kv_out),
            (format!("{attn}.v_proj"), hidden, kv_out),
            (format!("{attn}.o_proj"), q_out, hidden),
            (format!("{base}.mlp.gate_proj"), hidden, intermediate),
            (format!("{base}.mlp.up_proj"), hidden, intermediate),
            (format!("{base}.mlp.down_proj"), intermediate, hidden),
            (
                format!("{base}.attention_conv.kernel_projection"),
                hidden,
                conv_out,
            ),
            (
                format!("{base}.mlp_conv.kernel_projection"),
                hidden,
                conv_out,
            ),
        ]);
    }
    projs.push((
        "candidate_selector.hidden_projection".to_string(),
        hidden,
        config.selector_rank,
    ));
    projs
}

fn expected_non_linear_tensors(config: &DFlash2Config) -> Vec<(String, Vec<i64>)> {
    let hidden = config.hidden_size as i64;
    let head_dim = config.head_dim as i64;
    let conv_k = config.conv_kernel_size as i64;
    let mut dense = vec![
        ("hidden_norm.weight".to_string(), vec![hidden]),
        ("norm.weight".to_string(), vec![hidden]),
    ];
    for index in 0..config.num_hidden_layers {
        let base = format!("layers.{index}");
        dense.extend([
            (format!("{base}.self_attn.q_norm.weight"), vec![head_dim]),
            (format!("{base}.self_attn.k_norm.weight"), vec![head_dim]),
            (format!("{base}.input_layernorm.weight"), vec![hidden]),
            (
                format!("{base}.post_attention_layernorm.weight"),
                vec![hidden],
            ),
            (
                format!("{base}.attention_conv.base_kernel"),
                vec![2, conv_k, hidden],
            ),
            (
                format!("{base}.mlp_conv.base_kernel"),
                vec![2, conv_k, hidden],
            ),
        ]);
    }
    dense.extend([
        (
            "candidate_selector.predecessor_codebook".to_string(),
            vec![config.vocab_size as i64, config.selector_rank as i64],
        ),
        (
            "candidate_selector.successor_codebook".to_string(),
            vec![config.vocab_size as i64, config.selector_rank as i64],
        ),
    ]);
    dense
}

fn validate_prequantized_inventory(
    params: &HashMap<String, MxArray>,
    config: &DFlash2Config,
    format: DraftWeightFormat,
) -> Result<()> {
    let mut accounted = HashSet::<String>::with_capacity(params.len());
    let mut missing = Vec::<String>::new();
    let mut pending_nvfp4_s2 = Vec::<(String, MxArray)>::new();

    for (name, shape) in expected_non_linear_tensors(config) {
        let scales_key = format!("{name}.scales");
        if format == DraftWeightFormat::GgufPacked
            && matches!(
                name.as_str(),
                "candidate_selector.predecessor_codebook" | "candidate_selector.successor_codebook"
            )
            && params.contains_key(&scales_key)
        {
            let Some(array) = params.get(&name) else {
                missing.push(name);
                continue;
            };
            if array.ndim()? != 2 || array.shape_at(0)? != shape[0] {
                return Err(Error::from_reason(format!(
                    "DFlash2 GGUF quantized codebook '{name}' has shape {:?}, expected 2-D with {} rows",
                    array.shape()?.as_ref(),
                    shape[0]
                )));
            }
            accounted.insert(name.clone());
            accounted.insert(scales_key);
            let biases_key = format!("{name}.biases");
            if params.contains_key(&biases_key) {
                accounted.insert(biases_key);
            }
            continue;
        }
        let Some(array) = params.get(&name) else {
            missing.push(name);
            continue;
        };
        validate_tensor(array, &name, &shape)?;
        accounted.insert(name);
    }
    if let Some(mask_emb) = params.get(MASK_EMBEDDING_KEY) {
        validate_tensor(mask_emb, MASK_EMBEDDING_KEY, &[config.hidden_size as i64])?;
        accounted.insert(MASK_EMBEDDING_KEY.to_string());
    }

    for (prefix, input, output) in expected_linear_projections(config) {
        let in_i64 = input as i64;
        let out_i64 = output as i64;
        match format {
            DraftWeightFormat::FractionalQ4 => {
                let packed_k = format!("{prefix}.weight_packed");
                let scale_k = format!("{prefix}.weight_scale");
                let offset_k = format!("{prefix}.weight_offset");
                let weight_k = format!("{prefix}.weight");
                let has_any_q4 = params.contains_key(&packed_k)
                    || params.contains_key(&scale_k)
                    || params.contains_key(&offset_k);
                if has_any_q4 {
                    if params.contains_key(&weight_k) {
                        return Err(Error::from_reason(format!(
                            "DFlash2 fractional_q4 projection '{prefix}' has both dense '.weight' and '.weight_packed'"
                        )));
                    }
                    let (Some(p), Some(s), Some(o)) = (
                        params.get(&packed_k),
                        params.get(&scale_k),
                        params.get(&offset_k),
                    ) else {
                        for k in [&packed_k, &scale_k, &offset_k] {
                            if !params.contains_key(k) {
                                missing.push(k.clone());
                            }
                        }
                        continue;
                    };
                    if in_i64 % 8 != 0 {
                        return Err(Error::from_reason(format!(
                            "DFlash2 fractional_q4 projection '{prefix}' input dim {in_i64} is not divisible by 8"
                        )));
                    }
                    if p.dtype()? != DType::Uint8 || p.shape()?.as_ref() != [out_i64, in_i64 / 2] {
                        return Err(Error::from_reason(format!(
                            "DFlash2 fractional_q4 tensor '{packed_k}' has dtype {:?} shape {:?}, expected Uint8 [{out_i64}, {}]",
                            p.dtype()?,
                            p.shape()?.as_ref(),
                            in_i64 / 2
                        )));
                    }
                    let s_shape = s.shape()?;
                    let o_shape = o.shape()?;
                    if s_shape.len() != 2
                        || s_shape.as_ref() != o_shape.as_ref()
                        || s_shape[0] != out_i64
                        || s_shape[1] <= 0
                        || in_i64 % s_shape[1] != 0
                        || (in_i64 / s_shape[1]) % 128 != 0
                    {
                        return Err(Error::from_reason(format!(
                            "DFlash2 fractional_q4 scale/offset on '{prefix}' have shapes {:?} / {:?}, incompatible with [{out_i64}, {in_i64}]",
                            s_shape.as_ref(),
                            o_shape.as_ref()
                        )));
                    }
                    for (k, arr) in [(&scale_k, s), (&offset_k, o)] {
                        if !matches!(
                            arr.dtype()?,
                            DType::Float16 | DType::BFloat16 | DType::Float32
                        ) {
                            return Err(Error::from_reason(format!(
                                "DFlash2 fractional_q4 tensor '{k}' has dtype {:?}, expected floating point",
                                arr.dtype()?
                            )));
                        }
                    }
                    accounted.insert(packed_k);
                    accounted.insert(scale_k);
                    accounted.insert(offset_k);
                } else {
                    let Some(w) = params.get(&weight_k) else {
                        missing.push(weight_k);
                        continue;
                    };
                    validate_tensor(w, &weight_k, &[out_i64, in_i64])?;
                    accounted.insert(weight_k);
                }
            }
            DraftWeightFormat::ModelOptNvfp4 => {
                let weight_k = format!("{prefix}.weight");
                let scale_k = format!("{prefix}.weight_scale");
                let scale2_k = format!("{prefix}.weight_scale_2");
                let input_scale_k = format!("{prefix}.input_scale");
                if params.contains_key(&scale_k) || params.contains_key(&scale2_k) {
                    let (Some(w), Some(s), Some(s2)) = (
                        params.get(&weight_k),
                        params.get(&scale_k),
                        params.get(&scale2_k),
                    ) else {
                        for k in [&weight_k, &scale_k, &scale2_k] {
                            if params.contains_key(k) {
                                accounted.insert(k.clone());
                            } else {
                                missing.push(k.clone());
                            }
                        }
                        if params.contains_key(&input_scale_k) {
                            accounted.insert(input_scale_k);
                        }
                        continue;
                    };
                    if in_i64 % 16 != 0 {
                        return Err(Error::from_reason(format!(
                            "DFlash2 NVFP4 projection '{prefix}' input dim {in_i64} is not divisible by 16"
                        )));
                    }
                    let expected_w_shape = match w.dtype()? {
                        DType::Uint8 => [out_i64, in_i64 / 2],
                        DType::Uint32 => [out_i64, in_i64 / 8],
                        other => {
                            return Err(Error::from_reason(format!(
                                "DFlash2 NVFP4 tensor '{weight_k}' has dtype {other:?}, expected Uint8 or Uint32"
                            )));
                        }
                    };
                    if w.shape()?.as_ref() != expected_w_shape {
                        return Err(Error::from_reason(format!(
                            "DFlash2 NVFP4 tensor '{weight_k}' has shape {:?}, expected {expected_w_shape:?}",
                            w.shape()?.as_ref()
                        )));
                    }
                    if s.dtype()? != DType::Uint8 || s.shape()?.as_ref() != [out_i64, in_i64 / 16] {
                        return Err(Error::from_reason(format!(
                            "DFlash2 NVFP4 tensor '{scale_k}' has dtype {:?} shape {:?}, expected Uint8 [{out_i64}, {}]",
                            s.dtype()?,
                            s.shape()?.as_ref(),
                            in_i64 / 16
                        )));
                    }
                    if s2.size()? != 1
                        || !matches!(
                            s2.dtype()?,
                            DType::Float32 | DType::Float16 | DType::BFloat16
                        )
                    {
                        return Err(Error::from_reason(format!(
                            "DFlash2 NVFP4 tensor '{scale2_k}' must be a floating scalar, got {:?} {:?}",
                            s2.dtype()?,
                            s2.shape()?.as_ref()
                        )));
                    }
                    let s2_f32 = if s2.dtype()? == DType::Float32 {
                        s2.clone()
                    } else {
                        s2.astype(DType::Float32)?
                    };
                    pending_nvfp4_s2.push((scale2_k.clone(), s2_f32));
                    accounted.insert(weight_k);
                    accounted.insert(scale_k);
                    accounted.insert(scale2_k);
                    if params.contains_key(&input_scale_k) {
                        accounted.insert(input_scale_k);
                    }
                } else {
                    let Some(w) = params.get(&weight_k) else {
                        missing.push(weight_k);
                        continue;
                    };
                    validate_tensor(w, &weight_k, &[out_i64, in_i64])?;
                    accounted.insert(weight_k);
                    if params.contains_key(&input_scale_k) {
                        accounted.insert(input_scale_k);
                    }
                }
            }
            DraftWeightFormat::GgufPacked => {
                let weight_k = format!("{prefix}.weight");
                let scales_k = format!("{prefix}.scales");
                let biases_k = format!("{prefix}.biases");
                let scale_k = format!("{prefix}.scale");
                let input_scale_k = format!("{prefix}.input_scale");
                if params.contains_key(&scales_k) {
                    let Some(w) = params.get(&weight_k) else {
                        missing.push(weight_k);
                        continue;
                    };
                    if w.ndim()? != 2 || w.shape_at(0)? != out_i64 {
                        return Err(Error::from_reason(format!(
                            "DFlash2 GGUF quantized tensor '{weight_k}' has shape {:?}, expected 2-D with {out_i64} rows",
                            w.shape()?.as_ref()
                        )));
                    }
                    accounted.insert(weight_k);
                    accounted.insert(scales_k);
                    if params.contains_key(&biases_k) {
                        accounted.insert(biases_k);
                    }
                    if params.contains_key(&scale_k) {
                        accounted.insert(scale_k);
                    }
                    if params.contains_key(&input_scale_k) {
                        accounted.insert(input_scale_k);
                    }
                } else {
                    let Some(w) = params.get(&weight_k) else {
                        missing.push(weight_k);
                        continue;
                    };
                    validate_tensor(w, &weight_k, &[out_i64, in_i64])?;
                    accounted.insert(weight_k);
                    if params.contains_key(&input_scale_k) {
                        accounted.insert(input_scale_k);
                    }
                }
            }
            DraftWeightFormat::DenseBf16 => {
                return validate_tensor_inventory(params, config);
            }
        }
    }

    let mut unexpected = params
        .keys()
        .filter(|name| !accounted.contains(name.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    unexpected.sort();
    if !missing.is_empty() || !unexpected.is_empty() {
        missing.sort();
        return Err(Error::from_reason(format!(
            "DFlash2 tensor inventory mismatch: missing={missing:?}, unexpected={unexpected:?}"
        )));
    }
    if !pending_nvfp4_s2.is_empty() {
        let refs: Vec<&MxArray> = pending_nvfp4_s2.iter().map(|(_, arr)| arr).collect();
        MxArray::eval_arrays_with_context(&refs, "dflash2_nvfp4_weight_scale_2")?;
        for (scale2_k, s2_f32) in pending_nvfp4_s2 {
            let s2_val = s2_f32.to_float32()?[0];
            if !s2_val.is_finite() || s2_val <= 0.0 {
                return Err(Error::from_reason(format!(
                    "DFlash2 NVFP4 tensor '{scale2_k}' must be finite and strictly positive (> 0), got {s2_val}"
                )));
            }
        }
    }
    Ok(())
}

fn linear_proj_resident_bytes(proj: &LinearProj) -> u64 {
    match proj {
        LinearProj::Quantized(ql) => (ql.get_weight().nbytes() as u64)
            .saturating_add(ql.get_scales().nbytes() as u64)
            .saturating_add(ql.get_biases().map_or(0, |b| b.nbytes() as u64))
            .saturating_add(ql.get_bias().map_or(0, |b| b.nbytes() as u64))
            .saturating_add(ql.outer_scale().map_or(0, |o| o.nbytes() as u64))
            .saturating_add(ql.nvfp4_seg_scales_arrays().map_or(0, |(s, e)| {
                (s.nbytes() as u64).saturating_add(e.nbytes() as u64)
            })),
        LinearProj::Standard(lin) => (lin.get_weight().nbytes() as u64)
            .saturating_add(lin.get_bias().map_or(0, |b| b.nbytes() as u64)),
        LinearProj::SplashTiled64Q8(sq8) => (sq8.plane0().nbytes() as u64)
            .saturating_add(sq8.meta().nbytes() as u64)
            .saturating_add(sq8.bias().map_or(0, |b| b.nbytes() as u64)),
    }
}

fn resolve_gguf_draft_plq(
    prefix: &str,
    overrides: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> PerLayerQuant {
    let scoped = normalize_per_layer_key(&crate::utils::normalize_override_key(prefix));
    let bare = normalize_per_layer_key(prefix);
    overrides
        .get(&scoped)
        .or_else(|| overrides.get(&bare))
        .copied()
        .unwrap_or(default_plq)
}

fn build_fractional_q4_or_dense(
    params: &mut HashMap<String, MxArray>,
    prefix: &str,
    input: usize,
    output: usize,
) -> Result<LinearProj> {
    if let Some(mut ql) = build_fractional_q4_linear_tiled64(params, prefix)? {
        if ql.get_weight().shape_at(0)? != output as i64 {
            return Err(Error::from_reason(format!(
                "DFlash2 fractional_q4 '{prefix}' has {} rows, expected {output}",
                ql.get_weight().shape_at(0)?
            )));
        }
        ql.eval_packed_arrays("dflash2_fractional_q4")?;
        ql.ensure_cuda_device()?;
        params.remove(&format!("{prefix}.weight_packed"));
        params.remove(&format!("{prefix}.weight_scale"));
        params.remove(&format!("{prefix}.weight_offset"));
        params.remove(&format!("{prefix}.bias"));
        return Ok(LinearProj::Quantized(ql));
    }
    dense_linear(params, prefix, input, output)
}

fn build_modelopt_nvfp4_or_dense(
    params: &mut HashMap<String, MxArray>,
    prefix: &str,
    input: usize,
    output: usize,
) -> Result<LinearProj> {
    if let Some(ql) = build_modelopt_nvfp4_linear(params, prefix)? {
        if ql.get_weight().shape_at(0)? != output as i64 {
            return Err(Error::from_reason(format!(
                "DFlash2 NVFP4 '{prefix}' has {} rows, expected {output}",
                ql.get_weight().shape_at(0)?
            )));
        }
        params.remove(&format!("{prefix}.weight"));
        params.remove(&format!("{prefix}.weight_scale"));
        params.remove(&format!("{prefix}.weight_scale_2"));
        params.remove(&format!("{prefix}.input_scale"));
        params.remove(&format!("{prefix}.bias"));
        return Ok(LinearProj::Quantized(ql));
    }
    params.remove(&format!("{prefix}.input_scale"));
    dense_linear(params, prefix, input, output)
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_GGUF_KEEP_Q8_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn with_gguf_keep_q8_override<T>(override_val: Option<bool>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_GGUF_KEEP_Q8_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_GGUF_KEEP_Q8_OVERRIDE.with(|c| c.replace(override_val));
    let _guard = Guard(prev);
    f()
}

/// Whether GGUF `Q8_0` (`bits == 8`, `mode == Affine`) DFlash2 draft linear
/// projections re-quantize to `a4g64` (tiled `a4g64@t64` on Metal, row-major
/// `affine` Q4/g64 on CUDA for `affine_q4_g64_matmul_few` at `M <= 32` and
/// `qmm_sm80` at `M >= 33`) and `selector.hidden_projection` promotes to dense
/// BF16 at load time. Opt out via `MLX_DFLASH2_GGUF_KEEP_Q8=1`.
fn gguf_requantize_q8_enabled() -> bool {
    if !crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available() {
        return false;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(keep_q8) = TEST_GGUF_KEEP_Q8_OVERRIDE.with(std::cell::Cell::get) {
        return !keep_q8;
    }
    !matches!(
        std::env::var("MLX_DFLASH2_GGUF_KEEP_Q8")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON")
    )
}

#[derive(Default)]
struct GgufRequantStats {
    requantized_a4g64: usize,
    requantized_nvfp4_a4g64: usize,
    dense_selector_proj: bool,
}

/// Dequantize a row-major GGUF `NVFP4` tensor to materialized BF16 using FP32
/// dequantize arithmetic and optional FP32 outer scalar scale.
fn dequantize_gguf_nvfp4_to_bf16(
    weight: &MxArray,
    scales: &MxArray,
    outer_scale: Option<f32>,
) -> Result<MxArray> {
    let handle = unsafe {
        sys::mlx_dequantize(
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            16,
            4,
            DType::Float32 as i32,
            c"nvfp4".as_ptr(),
        )
    };
    if handle.is_null() {
        return Err(Error::from_reason(
            "mlx_dequantize(nvfp4) failed on a DFlash2 GGUF weight",
        ));
    }
    let f32_raw = MxArray::from_handle(handle, "dflash2_gguf_nvfp4_dequant")?;
    let f32_w = if f32_raw.dtype()? == DType::Float32 {
        f32_raw
    } else {
        f32_raw.astype(DType::Float32)?
    };
    let scaled = match outer_scale {
        Some(s) if (s - 1.0).abs() > 0.0 => f32_w.mul_scalar(f64::from(s))?,
        _ => f32_w,
    };
    let bf16 = scaled.astype(DType::BFloat16)?;
    bf16.eval();
    Ok(bf16)
}

/// Re-quantize a row-major GGUF `NVFP4` draft linear weight to `a4g64@t64`
/// on Metal (matching HF BF16 / Q8_0 Metal draft checkpoints). Large matrices
/// (e.g. `fc`) are dequantized and affine-quantized in 1024-row chunks so peak
/// transient RAM stays bounded while producing identical packed codes, scales,
/// and biases.
fn requantize_gguf_nvfp4_to_draft_a4g64(
    weight: MxArray,
    scales: MxArray,
    outer_scale: Option<f32>,
    prefix: &str,
    output: usize,
    input: usize,
) -> Result<QuantizedLinear> {
    const CHUNK_ROWS: i64 = 1024;
    const CHUNK_ELEMS_THRESHOLD: u64 = 32_000_000;
    let total_elems = (output as u64).saturating_mul(input as u64);
    if output as i64 <= CHUNK_ROWS || total_elems <= CHUNK_ELEMS_THRESHOLD {
        let bf16 = dequantize_gguf_nvfp4_to_bf16(&weight, &scales, outer_scale)?;
        drop(weight);
        drop(scales);
        let linear = quantize_draft_weight(&bf16, &format!("{prefix}.weight"))?;
        drop(bf16);
        return Ok(linear);
    }

    let rows = output as i64;
    let num_chunks = ((rows + CHUNK_ROWS - 1) / CHUNK_ROWS) as usize;
    let mut q_chunks = Vec::with_capacity(num_chunks);
    let mut s_chunks = Vec::with_capacity(num_chunks);
    let mut b_chunks = Vec::with_capacity(num_chunks);
    let mut start = 0i64;
    while start < rows {
        let end = (start + CHUNK_ROWS).min(rows);
        let w_sub = weight.slice_axis(0, start, end)?;
        let s_sub = scales.slice_axis(0, start, end)?;
        let bf16_sub = dequantize_gguf_nvfp4_to_bf16(&w_sub, &s_sub, outer_scale)?;
        let (q, s, b) = quantize_affine(&bf16_sub, DRAFT_GROUP_SIZE, DRAFT_BITS)?;
        drop(bf16_sub);
        q_chunks.push(q);
        s_chunks.push(s);
        b_chunks.push(b);
        start = end;
    }
    drop(weight);
    drop(scales);

    let packed = MxArray::concatenate_many(q_chunks.iter().collect(), Some(0))?;
    let q_scales = MxArray::concatenate_many(s_chunks.iter().collect(), Some(0))?;
    let q_biases = MxArray::concatenate_many(b_chunks.iter().collect(), Some(0))?;
    let mut linear = QuantizedLinear::new(
        packed,
        q_scales,
        Some(q_biases),
        None,
        DRAFT_GROUP_SIZE,
        DRAFT_BITS,
        "affine".to_string(),
    );
    linear.eval_packed_arrays("dflash2_gguf_nvfp4_a4g64")?;
    linear.ensure_cuda_device()?;
    drop(q_chunks);
    drop(s_chunks);
    drop(b_chunks);
    if kquant_tiled_enabled() && !linear.tile_kquant_layout_any_shape()? {
        return Err(Error::from_reason(format!(
            "DFlash2 GGUF NVFP4 draft projection '{prefix}' [{output}, {input}] did not tile to a{DRAFT_BITS}g{DRAFT_GROUP_SIZE}@t64"
        )));
    }
    Ok(linear)
}

/// Dequantize a row-major GGUF affine `Q8_0` tensor to materialized BF16
/// using FP32 scale/bias arithmetic (exact parity with `dequantize_sym_q8_g32`).
fn dequantize_gguf_q8_to_bf16(
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
    group_size: i32,
) -> Result<MxArray> {
    let s_f32 = if scales.dtype()? == DType::Float32 {
        scales.clone()
    } else {
        scales.astype(DType::Float32)?
    };
    let b_f32 = match biases {
        Some(b) if b.dtype()? == DType::Float32 => b.clone(),
        Some(b) => b.astype(DType::Float32)?,
        None => s_f32.mul_scalar(-128.0)?.astype(DType::Float32)?,
    };
    let handle = unsafe {
        sys::mlx_dequantize(
            weight.as_raw_ptr(),
            s_f32.as_raw_ptr(),
            b_f32.as_raw_ptr(),
            group_size,
            8,
            -1,
            c"affine".as_ptr(),
        )
    };
    if handle.is_null() {
        return Err(Error::from_reason(
            "mlx_dequantize(affine Q8_0) failed on a DFlash2 GGUF weight",
        ));
    }
    let bf16 = MxArray::from_handle(handle, "dflash2_gguf_q8_dequant")?.astype(DType::BFloat16)?;
    bf16.eval();
    Ok(bf16)
}

/// Re-quantize a row-major GGUF `Q8_0` draft linear weight to `a4g64@t64`
/// (matching HF BF16 DFlash2 checkpoints). Large matrices (e.g. `fc`) are
/// dequantized and affine-quantized in 1024-row chunks so peak transient RAM
/// stays bounded while producing bit-identical packed codes, scales, and biases.
fn requantize_gguf_q8_to_draft_a4g64(
    weight: MxArray,
    scales: MxArray,
    biases: Option<MxArray>,
    group_size: i32,
    prefix: &str,
    output: usize,
    input: usize,
) -> Result<QuantizedLinear> {
    const CHUNK_ROWS: i64 = 1024;
    const CHUNK_ELEMS_THRESHOLD: u64 = 32_000_000;
    let total_elems = (output as u64).saturating_mul(input as u64);
    if output as i64 <= CHUNK_ROWS || total_elems <= CHUNK_ELEMS_THRESHOLD {
        let bf16 = dequantize_gguf_q8_to_bf16(&weight, &scales, biases.as_ref(), group_size)?;
        drop(weight);
        drop(scales);
        drop(biases);
        let linear = quantize_draft_weight(&bf16, &format!("{prefix}.weight"))?;
        drop(bf16);
        return Ok(linear);
    }

    let rows = output as i64;
    let num_chunks = ((rows + CHUNK_ROWS - 1) / CHUNK_ROWS) as usize;
    let mut q_chunks = Vec::with_capacity(num_chunks);
    let mut s_chunks = Vec::with_capacity(num_chunks);
    let mut b_chunks = Vec::with_capacity(num_chunks);
    let mut start = 0i64;
    while start < rows {
        let end = (start + CHUNK_ROWS).min(rows);
        let w_sub = weight.slice_axis(0, start, end)?;
        let s_sub = scales.slice_axis(0, start, end)?;
        let b_sub = biases
            .as_ref()
            .map(|b| b.slice_axis(0, start, end))
            .transpose()?;
        let bf16_sub = dequantize_gguf_q8_to_bf16(&w_sub, &s_sub, b_sub.as_ref(), group_size)?;
        let (q, s, b) = quantize_affine(&bf16_sub, DRAFT_GROUP_SIZE, DRAFT_BITS)?;
        drop(bf16_sub);
        q_chunks.push(q);
        s_chunks.push(s);
        b_chunks.push(b);
        start = end;
    }
    drop(weight);
    drop(scales);
    drop(biases);

    let packed = MxArray::concatenate_many(q_chunks.iter().collect(), Some(0))?;
    let q_scales = MxArray::concatenate_many(s_chunks.iter().collect(), Some(0))?;
    let q_biases = MxArray::concatenate_many(b_chunks.iter().collect(), Some(0))?;
    let mut linear = QuantizedLinear::new(
        packed,
        q_scales,
        Some(q_biases),
        None,
        DRAFT_GROUP_SIZE,
        DRAFT_BITS,
        "affine".to_string(),
    );
    linear.eval_packed_arrays("dflash2_gguf_a4g64")?;
    linear.ensure_cuda_device()?;
    drop(q_chunks);
    drop(s_chunks);
    drop(b_chunks);
    if kquant_tiled_enabled() && !linear.tile_kquant_layout_any_shape()? {
        return Err(Error::from_reason(format!(
            "DFlash2 GGUF draft projection '{prefix}' [{output}, {input}] did not tile to a{DRAFT_BITS}g{DRAFT_GROUP_SIZE}@t64"
        )));
    }
    Ok(linear)
}

#[allow(clippy::too_many_arguments)]
fn build_gguf_or_dense(
    params: &mut HashMap<String, MxArray>,
    tiled: &mut Vec<String>,
    prefix: &str,
    input: usize,
    output: usize,
    default_plq: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
    scalar_scales: &HashMap<String, f32>,
    stats: &mut GgufRequantStats,
) -> Result<LinearProj> {
    if params.contains_key(&format!("{prefix}.scales")) {
        let plq = resolve_gguf_draft_plq(prefix, overrides, default_plq);
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");
        let scale_key = format!("{prefix}.scale");
        let bias_key = format!("{prefix}.bias");

        // On Metal, re-quantize GGUF `Q8_0` draft linear projections to
        // `a4g64@t64` (halving draft DRAM bandwidth and resident footprint to
        // match HF BF16 draft checkpoints) and promote `selector.hidden_projection`
        // to dense BF16 (eliminating the narrow 8-TG Q8_0 underfill cliff).
        // Opt out via `MLX_DFLASH2_GGUF_KEEP_Q8=1`.
        if gguf_requantize_q8_enabled()
            && plq.mode == PerLayerMode::Affine
            && plq.bits == 8
            && plq.layout == KQuantLayout::RowMajor
            && plq.input_amax.is_none()
            && !params.contains_key(&scale_key)
            && !params.contains_key(&bias_key)
        {
            let is_selector_hidden = prefix == "candidate_selector.hidden_projection";
            let can_requant_a4 = !is_selector_hidden
                && (kquant_tiled_enabled()
                    || (crate::accelerator::cuda_ops_available() && input >= 1024))
                && kquant_tileable(output as i64, input as i64);
            if is_selector_hidden || can_requant_a4 {
                let valid_q8 = match (params.get(&weight_key), params.get(&scales_key)) {
                    (Some(w), Some(s)) => {
                        let w_ok = w.dtype()? == DType::Uint32
                            && w.ndim()? == 2
                            && w.shape_at(0)? == output as i64
                            && input.is_multiple_of(4)
                            && w.shape_at(1)? * 4 == input as i64;
                        let s_ok = matches!(
                            s.dtype()?,
                            DType::Float16 | DType::BFloat16 | DType::Float32
                        ) && s.ndim()? == 2
                            && s.shape_at(0)? == output as i64
                            && s.shape_at(1)? > 0
                            && matches!(plq.group_size, 32 | 64 | 128)
                            && s.shape_at(1)? * i64::from(plq.group_size) == input as i64;
                        let b_ok = match params.get(&biases_key) {
                            Some(b) => {
                                matches!(
                                    b.dtype()?,
                                    DType::Float16 | DType::BFloat16 | DType::Float32
                                ) && b.shape()?.as_ref() == s.shape()?.as_ref()
                            }
                            None => true,
                        };
                        w_ok && s_ok && b_ok
                    }
                    _ => false,
                };
                if valid_q8 {
                    let weight = params.remove(&weight_key).ok_or_else(|| {
                        Error::from_reason(format!(
                            "DFlash2 GGUF projection '{prefix}' missing '{weight_key}'"
                        ))
                    })?;
                    let scales = params.remove(&scales_key).ok_or_else(|| {
                        Error::from_reason(format!(
                            "DFlash2 GGUF projection '{prefix}' missing '{scales_key}'"
                        ))
                    })?;
                    let biases = params.remove(&biases_key);
                    if is_selector_hidden {
                        let bf16 = dequantize_gguf_q8_to_bf16(
                            &weight,
                            &scales,
                            biases.as_ref(),
                            plq.group_size,
                        )?;
                        drop(weight);
                        drop(scales);
                        drop(biases);
                        let bf16 = promote_cuda_device(bf16)?;
                        stats.dense_selector_proj = true;
                        return Ok(LinearProj::Standard(Linear::from_weights(&bf16, None)?));
                    }
                    let ql = requantize_gguf_q8_to_draft_a4g64(
                        weight,
                        scales,
                        biases,
                        plq.group_size,
                        prefix,
                        output,
                        input,
                    )?;
                    stats.requantized_a4g64 += 1;
                    return Ok(LinearProj::Quantized(ql));
                }
            }
        }

        // On Metal, re-quantize GGUF `NVFP4` draft linear projections to
        // `a4g64@t64` (matching HF BF16 / Q8_0 Metal draft checkpoints so
        // decode hits `qmm_m8_nax_t64` and `q|k|v`/`gate|up`/`context_kv`
        // row-merging activates) and promote `selector.hidden_projection` to
        // dense BF16. Opt out via `MLX_DFLASH2_GGUF_KEEP_Q8=1`.
        if crate::accelerator::host_has_metal()
            && !crate::accelerator::cuda_ops_available()
            && gguf_requantize_q8_enabled()
            && plq.mode == PerLayerMode::Nvfp4
            && plq.bits == 4
            && plq.group_size == 16
            && plq.layout == KQuantLayout::RowMajor
            && !params.contains_key(&bias_key)
            && !params.contains_key(&biases_key)
        {
            let is_selector_hidden = prefix == "candidate_selector.hidden_projection";
            let can_requant_a4 = !is_selector_hidden
                && kquant_tiled_enabled()
                && kquant_tileable(output as i64, input as i64);
            if is_selector_hidden || can_requant_a4 {
                let outer_scale_res: Result<(bool, Option<f32>)> = if let Some(&val) =
                    scalar_scales.get(&scale_key)
                {
                    if !val.is_finite() {
                        Err(Error::from_reason(format!(
                            "Non-finite outer scale value on '{scale_key}'"
                        )))
                    } else {
                        Ok((true, Some(val)))
                    }
                } else if let Some(scale_arr) = params.get(&scale_key) {
                    if scale_arr.size()? == 1 {
                        let f32_arr = if scale_arr.dtype()? == DType::Float32 {
                            scale_arr.clone()
                        } else {
                            scale_arr.astype(DType::Float32)?
                        };
                        let vals = f32_arr.to_float32()?;
                        let val = vals.first().copied().ok_or_else(|| {
                            Error::from_reason(format!("Empty outer scale tensor '{scale_key}'"))
                        })?;
                        if !val.is_finite() {
                            Err(Error::from_reason(format!(
                                "Non-finite outer scale value on '{scale_key}'"
                            )))
                        } else {
                            Ok((true, Some(val)))
                        }
                    } else {
                        Ok((false, None))
                    }
                } else {
                    Ok((true, None))
                };
                let (scale_ok, outer_scale) = outer_scale_res?;
                let valid_nvfp4 = scale_ok
                    && match (params.get(&weight_key), params.get(&scales_key)) {
                        (Some(w), Some(s)) => {
                            let w_ok = w.dtype()? == DType::Uint32
                                && w.ndim()? == 2
                                && w.shape_at(0)? == output as i64
                                && input.is_multiple_of(8)
                                && w.shape_at(1)? * 8 == input as i64;
                            let s_ok = s.dtype()? == DType::Uint8
                                && s.ndim()? == 2
                                && s.shape_at(0)? == output as i64
                                && input.is_multiple_of(16)
                                && s.shape_at(1)? * 16 == input as i64;
                            w_ok && s_ok
                        }
                        _ => false,
                    };
                if valid_nvfp4 {
                    let weight = params.remove(&weight_key).ok_or_else(|| {
                        Error::from_reason(format!(
                            "DFlash2 GGUF projection '{prefix}' missing '{weight_key}'"
                        ))
                    })?;
                    let scales = params.remove(&scales_key).ok_or_else(|| {
                        Error::from_reason(format!(
                            "DFlash2 GGUF projection '{prefix}' missing '{scales_key}'"
                        ))
                    })?;
                    params.remove(&scale_key);
                    params.remove(&format!("{prefix}.input_scale"));
                    if is_selector_hidden {
                        let bf16 = dequantize_gguf_nvfp4_to_bf16(&weight, &scales, outer_scale)?;
                        drop(weight);
                        drop(scales);
                        stats.dense_selector_proj = true;
                        return Ok(LinearProj::Standard(Linear::from_weights(&bf16, None)?));
                    }
                    let ql = requantize_gguf_nvfp4_to_draft_a4g64(
                        weight,
                        scales,
                        outer_scale,
                        prefix,
                        output,
                        input,
                    )?;
                    stats.requantized_nvfp4_a4g64 += 1;
                    return Ok(LinearProj::Quantized(ql));
                }
            }
        }

        // Symmetric ggml affine formats (Q8_0 -> 128, Q4_0 -> 8) omit `.biases`
        // during direct GGUF preload; synthesize the exact negative zero-point
        // multiple when absent so `build_ql` and symmetric-Q8 compaction work.
        if plq.mode == PerLayerMode::Affine
            && !params.contains_key(&biases_key)
            && matches!(plq.bits, 4 | 8)
            && let Some(scales) = params.get(&scales_key)
        {
            let zero_point = f64::from(1i32 << (plq.bits - 1));
            let biases = scales.mul_scalar(-zero_point)?;
            params.insert(biases_key.clone(), biases);
        }
        let cached_nvfp4_scale = (plq.mode == PerLayerMode::Nvfp4)
            .then(|| scalar_scales.get(&scale_key).copied())
            .flatten();
        let mut ql = build_ql(
            params,
            prefix,
            plq,
            QlBuildSpec {
                tiling: QlTiling::TileCollect(tiled),
                nvfp4_outer_scale_policy: if cached_nvfp4_scale.is_some() {
                    Nvfp4OuterScalePolicy::ExternalCaller
                } else {
                    Nvfp4OuterScalePolicy::Standard
                },
                ..QlBuildSpec::standard("dflash2_gguf")
            },
        )?
        .ok_or_else(|| {
            Error::from_reason(format!(
                "DFlash2 GGUF projection '{prefix}' has '.scales' but no complete quant group"
            ))
        })?;
        if let Some(val) = cached_nvfp4_scale {
            if !val.is_finite() {
                return Err(Error::from_reason(format!(
                    "Non-finite outer scale value on '{scale_key}'"
                )));
            }
            let scale_arr = MxArray::from_float32(&[val], &[1])?;
            ql = ql.with_outer_scale_with_value(scale_arr, val);
        }
        if ql.get_weight().shape_at(0)? != output as i64 {
            return Err(Error::from_reason(format!(
                "DFlash2 GGUF projection '{prefix}' has {} rows, expected {output}",
                ql.get_weight().shape_at(0)?
            )));
        }
        ql.try_compact_symmetric_q8_f16()?;
        params.remove(&weight_key);
        params.remove(&scales_key);
        params.remove(&biases_key);
        params.remove(&scale_key);
        params.remove(&bias_key);
        params.remove(&format!("{prefix}.input_scale"));
        return Ok(LinearProj::Quantized(ql));
    }
    params.remove(&format!("{prefix}.input_scale"));
    let key = format!("{prefix}.weight");
    let weight = required(params, &key, &[output as i64, input as i64])?;
    ensure_dense_weight_floating(&key, &weight)?;
    Ok(LinearProj::Standard(Linear::from_weights(&weight, None)?))
}

fn grouped_conv_prequantized(
    params: &mut HashMap<String, MxArray>,
    tiled: &mut Vec<String>,
    base: &str,
    name: &str,
    config: &DFlash2Config,
    build_proj: &mut impl FnMut(
        &mut HashMap<String, MxArray>,
        &mut Vec<String>,
        &str,
        usize,
        usize,
    ) -> Result<LinearProj>,
) -> Result<GroupedDynamicCausalConv> {
    let hidden = config.hidden_size;
    let groups = hidden / config.conv_group_size;
    let kernel_projection = build_proj(
        params,
        tiled,
        &format!("{base}.{name}.kernel_projection"),
        hidden,
        2 * config.conv_kernel_size * groups,
    )?;
    let raw_base = required(
        params,
        &format!("{base}.{name}.base_kernel"),
        &[2, config.conv_kernel_size as i64, hidden as i64],
    )?;
    // Cast F32 `base_kernel` (e.g. from GGUF) to BF16 when `kernel_projection`
    // produces BF16 activations so the fused `mlx_dflash2_conv` GPU kernel activates.
    let proj_is_bf16 = match &kernel_projection {
        LinearProj::Standard(lin) => lin.get_weight().dtype()? == DType::BFloat16,
        LinearProj::Quantized(_) | LinearProj::SplashTiled64Q8(_) => true,
    };
    let base_kernel = if raw_base.dtype()? == DType::Float32 && proj_is_bf16 {
        raw_base.astype(DType::BFloat16)?
    } else {
        raw_base
    };
    Ok(GroupedDynamicCausalConv {
        base_kernel,
        kernel_projection,
        kernel_size: config.conv_kernel_size,
        group_size: config.conv_group_size,
    })
}

pub fn expected_tensor_shapes(config: &DFlash2Config) -> Vec<(String, Vec<i64>)> {
    let hidden = config.hidden_size as i64;
    let intermediate = config.intermediate_size as i64;
    let groups = config.hidden_size / config.conv_group_size;
    let mut expected = vec![
        (
            "fc.weight".to_string(),
            vec![hidden, hidden * config.target_layers.len() as i64],
        ),
        ("hidden_norm.weight".to_string(), vec![hidden]),
        ("norm.weight".to_string(), vec![hidden]),
    ];
    for index in 0..config.num_hidden_layers {
        let base = format!("layers.{index}");
        let attention = format!("{base}.self_attn");
        expected.extend([
            (
                format!("{attention}.q_proj.weight"),
                vec![
                    (config.num_attention_heads * config.head_dim) as i64,
                    hidden,
                ],
            ),
            (
                format!("{attention}.k_proj.weight"),
                vec![
                    (config.num_key_value_heads * config.head_dim) as i64,
                    hidden,
                ],
            ),
            (
                format!("{attention}.v_proj.weight"),
                vec![
                    (config.num_key_value_heads * config.head_dim) as i64,
                    hidden,
                ],
            ),
            (
                format!("{attention}.o_proj.weight"),
                vec![
                    hidden,
                    (config.num_attention_heads * config.head_dim) as i64,
                ],
            ),
            (
                format!("{attention}.q_norm.weight"),
                vec![config.head_dim as i64],
            ),
            (
                format!("{attention}.k_norm.weight"),
                vec![config.head_dim as i64],
            ),
            (
                format!("{base}.mlp.gate_proj.weight"),
                vec![intermediate, hidden],
            ),
            (
                format!("{base}.mlp.up_proj.weight"),
                vec![intermediate, hidden],
            ),
            (
                format!("{base}.mlp.down_proj.weight"),
                vec![hidden, intermediate],
            ),
            (format!("{base}.input_layernorm.weight"), vec![hidden]),
            (
                format!("{base}.post_attention_layernorm.weight"),
                vec![hidden],
            ),
            (
                format!("{base}.attention_conv.base_kernel"),
                vec![2, config.conv_kernel_size as i64, hidden],
            ),
            (
                format!("{base}.attention_conv.kernel_projection.weight"),
                vec![(2 * config.conv_kernel_size * groups) as i64, hidden],
            ),
            (
                format!("{base}.mlp_conv.base_kernel"),
                vec![2, config.conv_kernel_size as i64, hidden],
            ),
            (
                format!("{base}.mlp_conv.kernel_projection.weight"),
                vec![(2 * config.conv_kernel_size * groups) as i64, hidden],
            ),
        ]);
    }
    expected.extend([
        (
            "candidate_selector.predecessor_codebook".to_string(),
            vec![config.vocab_size as i64, config.selector_rank as i64],
        ),
        (
            "candidate_selector.successor_codebook".to_string(),
            vec![config.vocab_size as i64, config.selector_rank as i64],
        ),
        (
            "candidate_selector.hidden_projection.weight".to_string(),
            vec![config.selector_rank as i64, hidden],
        ),
    ]);
    expected
}

pub fn validate_tensor_inventory(
    params: &HashMap<String, MxArray>,
    config: &DFlash2Config,
) -> Result<()> {
    let expected = expected_tensor_shapes(config);
    let expected_names = expected
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<std::collections::HashSet<_>>();
    let mut missing = Vec::new();
    for (name, shape) in &expected {
        let Some(array) = params.get(name) else {
            missing.push(name.clone());
            continue;
        };
        validate_tensor(array, name, shape)?;
    }
    if let Some(mask_emb) = params.get(MASK_EMBEDDING_KEY) {
        validate_tensor(mask_emb, MASK_EMBEDDING_KEY, &[config.hidden_size as i64])?;
    }
    let mut unexpected = params
        .keys()
        .filter(|name| {
            !expected_names.contains(name.as_str()) && name.as_str() != MASK_EMBEDDING_KEY
        })
        .cloned()
        .collect::<Vec<_>>();
    unexpected.sort();
    if !missing.is_empty() || !unexpected.is_empty() {
        missing.sort();
        return Err(Error::from_reason(format!(
            "DFlash2 tensor inventory mismatch: missing={missing:?}, unexpected={unexpected:?}"
        )));
    }
    Ok(())
}

/// The validated `config.json` of the DFlash2 checkpoint directory `path`.
pub fn read_dflash2_config(path: &Path) -> Result<DFlash2Config> {
    let (config, _, _) = read_dflash2_config_details(path)?;
    Ok(config)
}

fn read_dflash2_config_details(path: &Path) -> Result<(DFlash2Config, bool, serde_json::Value)> {
    if !path.is_dir() {
        return Err(Error::from_reason(format!(
            "DFlash2 path is not a directory: {}",
            path.display()
        )));
    }
    let config_data = fs::read_to_string(path.join("config.json")).map_err(|error| {
        Error::from_reason(format!("Failed to read DFlash2 config.json: {error}"))
    })?;
    let raw_json: serde_json::Value = serde_json::from_str(&config_data).map_err(|error| {
        Error::from_reason(format!("Failed to parse DFlash2 config.json: {error}"))
    })?;
    let raw: RawConfig = serde_json::from_value(raw_json.clone()).map_err(|error| {
        Error::from_reason(format!("Failed to parse DFlash2 config.json: {error}"))
    })?;
    let traditional_rope = raw.traditional_rope()?;
    let config = DFlash2Config::from_raw(raw)?;
    Ok((config, traditional_rope, raw_json))
}

/// Bytes of the DFlash2 checkpoint file(s) in `path`, before it loads.
pub fn dflash2_file_bytes(path: &Path) -> Result<u64> {
    let tensor_files = resolve_safetensors_files(path)?;
    let mut bytes = 0u64;
    for tensor_path in &tensor_files {
        let len = fs::metadata(tensor_path)
            .map(|metadata| metadata.len())
            .map_err(|error| {
                Error::from_reason(format!("Failed to stat {}: {error}", tensor_path.display()))
            })?;
        bytes = bytes.saturating_add(len);
    }
    let sidecar = path.join("mask_embedding.safetensors");
    if sidecar.is_file() {
        bytes = bytes.saturating_add(
            fs::metadata(&sidecar)
                .map(|metadata| metadata.len())
                .map_err(|error| {
                    Error::from_reason(format!("Failed to stat {}: {error}", sidecar.display()))
                })?,
        );
    }
    Ok(bytes)
}

fn selector_quant_enabled() -> bool {
    std::env::var("MLX_DFLASH2_SELECTOR_QUANT").is_ok_and(|v| v == "1")
}

fn is_quantized_draft_tensor(name: &str, selector_quant: bool) -> bool {
    if name == "fc.weight" {
        return true;
    }
    if name == "candidate_selector.hidden_projection.weight" {
        return selector_quant;
    }
    name.strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(_, suffix)| {
            matches!(
                suffix,
                "self_attn.q_proj.weight"
                    | "self_attn.k_proj.weight"
                    | "self_attn.v_proj.weight"
                    | "self_attn.o_proj.weight"
                    | "mlp.gate_proj.weight"
                    | "mlp.up_proj.weight"
                    | "mlp.down_proj.weight"
                    | "attention_conv.kernel_projection.weight"
                    | "mlp_conv.kernel_projection.weight"
            )
        })
}

fn is_context_kv_tensor(name: &str) -> bool {
    name.strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(_, suffix)| {
            matches!(
                suffix,
                "self_attn.k_proj.weight" | "self_attn.v_proj.weight"
            )
        })
}

fn quantized_q4_g64_bytes(info: &TensorInfo) -> u128 {
    let numel = info.numel() as u128;
    let elem_bytes = info.dtype.byte_size() as u128;
    (numel / 2) + numel.div_ceil(DRAFT_GROUP_SIZE as u128) * 2 * elem_bytes
}

fn merges_context_kv(config: &DFlash2Config) -> bool {
    let kv_rows = (config.num_key_value_heads * config.head_dim) as i64;
    let tiled = crate::models::quant_dispatch::kquant_tiled_enabled();
    config.num_hidden_layers > 0
        && ((tiled && kv_rows % crate::models::quant_dispatch::KQUANT_TILE_ROWS == 0)
            || (!tiled && crate::accelerator::cuda_ops_available()))
}

/// Estimated post-load resident weight bytes of the DFlash2 checkpoint in
/// `path`, matching `load_dflash2` (affine Q4/group64 for every `draft_linear`
/// projection + merged `context_kv` when enabled, and dense file-dtype bytes
/// for norms, codebooks, `base_kernel`, dense `hidden_projection`, and
/// `mask_embedding`).
///
/// Parses `model.safetensors` (and optional `mask_embedding.safetensors`) JSON
/// headers without reading payloads so mixed dtypes (e.g. F32 codebooks
/// alongside BF16 projections) are priced accurately; falls back to the
/// config-geometry estimate clamped to `dflash2_file_bytes(path)` for synthetic
/// non-safetensors test files.
pub fn dflash2_resident_bytes(path: &Path, config: &DFlash2Config) -> Result<u64> {
    let tensor_files = resolve_safetensors_files(path)?;
    let selector_quant = selector_quant_enabled();
    let merge_kv = merges_context_kv(config);

    let mut all_tensors: HashMap<String, TensorInfo> = HashMap::new();
    let mut headers_ok = true;
    for tensor_path in &tensor_files {
        match SafeTensorsFile::load(tensor_path) {
            Ok(sf) if !sf.tensors.is_empty() => {
                all_tensors.extend(sf.tensors);
            }
            _ => {
                headers_ok = false;
                break;
            }
        }
    }

    if headers_ok && !all_tensors.is_empty() {
        let is_fractional_q4 = all_tensors
            .keys()
            .any(|k| k.ends_with(".weight_packed") || k.ends_with(".weight_offset"));
        let is_modelopt_nvfp4 = !is_fractional_q4
            && all_tensors
                .keys()
                .any(|k| k.ends_with(".weight_scale") || k.ends_with(".weight_scale_2"));

        let mut total = 0u128;
        if is_fractional_q4 {
            for (name, info) in &all_tensors {
                let bytes = if let Some(prefix) = name
                    .strip_suffix(".weight_scale")
                    .or_else(|| name.strip_suffix(".weight_offset"))
                {
                    // Replicated 4× from gs=256 -> gs=64: pure BF16 sidecars
                    // stay BF16 (2 B/elem, enabling Metal `a4g64@t64`), while
                    // F32/F16 source sidecars promote to F32 (4 B/elem) so
                    // fractional offsets are never truncated.
                    let both_bf16 = all_tensors
                        .get(&format!("{prefix}.weight_scale"))
                        .is_some_and(|s| matches!(s.dtype, SafeTensorDType::BF16))
                        && all_tensors
                            .get(&format!("{prefix}.weight_offset"))
                            .is_some_and(|o| matches!(o.dtype, SafeTensorDType::BF16));
                    let elem_bytes: u128 = if both_bf16 { 2 } else { 4 };
                    (info.numel() as u128) * 4 * elem_bytes
                } else {
                    info.byte_size() as u128
                };
                total = total.saturating_add(bytes);
                if merge_kv
                    && let Some(prefix) = name
                        .strip_suffix(".weight_packed")
                        .or_else(|| name.strip_suffix(".weight_scale"))
                        .or_else(|| name.strip_suffix(".weight_offset"))
                    && is_context_kv_tensor(&format!("{prefix}.weight"))
                {
                    total = total.saturating_add(bytes);
                }
            }
        } else if is_modelopt_nvfp4 {
            for (name, info) in &all_tensors {
                if name.ends_with(".input_scale") {
                    continue;
                }
                total = total.saturating_add(info.byte_size() as u128);
            }
        } else {
            for (name, info) in &all_tensors {
                if is_quantized_draft_tensor(name, selector_quant)
                    && !matches!(info.dtype, SafeTensorDType::U8 | SafeTensorDType::U32)
                {
                    let q4_bytes = quantized_q4_g64_bytes(info);
                    total = total.saturating_add(q4_bytes);
                    if merge_kv && is_context_kv_tensor(name) {
                        total = total.saturating_add(q4_bytes);
                    }
                } else {
                    total = total.saturating_add(info.byte_size() as u128);
                }
            }
        }
        let sidecar = path.join("mask_embedding.safetensors");
        if !all_tensors.contains_key(MASK_EMBEDDING_KEY) && sidecar.is_file() {
            let sidecar_bytes = match SafeTensorsFile::load(&sidecar) {
                Ok(sidecar_sf) if !sidecar_sf.tensors.is_empty() => {
                    sidecar_sf.tensors.values().fold(0u128, |acc, info| {
                        acc.saturating_add(info.byte_size() as u128)
                    })
                }
                _ => fs::metadata(&sidecar).map_or(0, |m| m.len() as u128),
            };
            total = total.saturating_add(sidecar_bytes);
        }
        return Ok(u64::try_from(total).unwrap_or(u64::MAX));
    }

    let file_bytes = dflash2_file_bytes(path)?;
    let hidden = config.hidden_size as u128;
    let intermediate = config.intermediate_size as u128;
    let layers = config.num_hidden_layers as u128;
    let q_rows = (config.num_attention_heads * config.head_dim) as u128;
    let kv_rows = (config.num_key_value_heads * config.head_dim) as u128;
    let groups = (config.hidden_size / config.conv_group_size.max(1)) as u128;
    let conv_proj_rows = (2 * config.conv_kernel_size) as u128 * groups;

    // Quantized (`draft_linear`, affine Q4/group64 -> 9/16 B/elem).
    let fc_elems = hidden * (hidden * config.target_layers.len() as u128);
    let per_layer_q4_elems = q_rows * hidden
        + kv_rows * hidden
        + kv_rows * hidden
        + hidden * q_rows
        + intermediate * hidden
        + intermediate * hidden
        + hidden * intermediate
        + 2 * (conv_proj_rows * hidden);
    let mut q4_elems = fc_elems + layers * per_layer_q4_elems;
    if selector_quant {
        q4_elems += config.selector_rank as u128 * hidden;
    }

    // Cross-layer merged `context_kv` copy built in `DFlash2Model::merge_projections`.
    if merge_kv {
        q4_elems += layers * 2 * kv_rows * hidden;
    }

    // Dense BF16 tensors (2 B/elem): norms, conv base kernels, codebooks,
    // selector hidden projection (unless quantized), and optional mask_embedding.
    let norms_and_mask = 3 * hidden; // hidden_norm + norm + mask_embedding
    let per_layer_dense_elems = 2 * config.head_dim as u128
        + 2 * hidden
        + 2 * (2 * config.conv_kernel_size as u128 * hidden);
    let mut dense_elems = norms_and_mask
        + layers * per_layer_dense_elems
        + 2 * config.vocab_size as u128 * config.selector_rank as u128;
    if !selector_quant {
        dense_elems += config.selector_rank as u128 * hidden;
    }

    let q4_bytes = (q4_elems * 9) / 16;
    let dense_bytes = dense_elems * 2;
    let total = u64::try_from(q4_bytes + dense_bytes).unwrap_or(u64::MAX);
    Ok(total.min(file_bytes))
}

fn build_prequantized_dflash2_model(
    config: DFlash2Config,
    mut params: HashMap<String, MxArray>,
    mask_embedding: Option<MxArray>,
    traditional_rope: bool,
    packed_codebook_plq: Option<(PerLayerQuant, &HashMap<String, PerLayerQuant>)>,
    mut build_proj: impl FnMut(
        &mut HashMap<String, MxArray>,
        &mut Vec<String>,
        &str,
        usize,
        usize,
    ) -> Result<LinearProj>,
) -> Result<(DFlash2Model, u64)> {
    let execution_policy = DraftExecutionPolicy::default_for_config(&config);
    let hidden = config.hidden_size;
    let mut resident_bytes = mask_embedding.as_ref().map_or(0u64, |m| m.nbytes() as u64);
    let mut tiled = Vec::<String>::new();

    let fc = build_proj(
        &mut params,
        &mut tiled,
        "fc",
        hidden * config.target_layers.len(),
        hidden,
    )?;
    resident_bytes = resident_bytes.saturating_add(linear_proj_resident_bytes(&fc));
    release_tiled_kquant_sources(&mut params, &mut tiled);

    let hidden_norm = norm(
        &mut params,
        "hidden_norm.weight",
        hidden,
        config.rms_norm_eps,
    )?;
    resident_bytes = resident_bytes.saturating_add(hidden_norm.weight().nbytes() as u64);
    let final_norm = norm(&mut params, "norm.weight", hidden, config.rms_norm_eps)?;
    resident_bytes = resident_bytes.saturating_add(final_norm.weight().nbytes() as u64);

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for index in 0..config.num_hidden_layers {
        let base = format!("layers.{index}");
        let attention_base = format!("{base}.self_attn");
        let q_proj = build_proj(
            &mut params,
            &mut tiled,
            &format!("{attention_base}.q_proj"),
            hidden,
            config.num_attention_heads * config.head_dim,
        )?;
        let k_proj = build_proj(
            &mut params,
            &mut tiled,
            &format!("{attention_base}.k_proj"),
            hidden,
            config.num_key_value_heads * config.head_dim,
        )?;
        let v_proj = build_proj(
            &mut params,
            &mut tiled,
            &format!("{attention_base}.v_proj"),
            hidden,
            config.num_key_value_heads * config.head_dim,
        )?;
        let o_proj = build_proj(
            &mut params,
            &mut tiled,
            &format!("{attention_base}.o_proj"),
            config.num_attention_heads * config.head_dim,
            hidden,
        )?;
        let q_norm = norm(
            &mut params,
            &format!("{attention_base}.q_norm.weight"),
            config.head_dim,
            config.rms_norm_eps,
        )?;
        let k_norm = norm(
            &mut params,
            &format!("{attention_base}.k_norm.weight"),
            config.head_dim,
            config.rms_norm_eps,
        )?;
        resident_bytes = resident_bytes
            .saturating_add(linear_proj_resident_bytes(&q_proj))
            .saturating_add(linear_proj_resident_bytes(&k_proj))
            .saturating_add(linear_proj_resident_bytes(&v_proj))
            .saturating_add(linear_proj_resident_bytes(&o_proj))
            .saturating_add(q_norm.weight().nbytes() as u64)
            .saturating_add(k_norm.weight().nbytes() as u64);
        let attention = DFlash2Attention {
            tensor_attention_enabled: execution_policy.tensor_attention(),
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            qkv_proj: None,
            q_norm,
            k_norm,
            rope: RoPE::new(
                config.head_dim as i32,
                Some(traditional_rope),
                Some(config.rope_theta),
                None,
            ),
            num_heads: config.num_attention_heads as i64,
            num_kv_heads: config.num_key_value_heads as i64,
            head_dim: config.head_dim as i64,
        };

        let mlp_base = format!("{base}.mlp");
        let gate_proj = build_proj(
            &mut params,
            &mut tiled,
            &format!("{mlp_base}.gate_proj"),
            hidden,
            config.intermediate_size,
        )?;
        let up_proj = build_proj(
            &mut params,
            &mut tiled,
            &format!("{mlp_base}.up_proj"),
            hidden,
            config.intermediate_size,
        )?;
        let down_proj = build_proj(
            &mut params,
            &mut tiled,
            &format!("{mlp_base}.down_proj"),
            config.intermediate_size,
            hidden,
        )?;
        resident_bytes = resident_bytes
            .saturating_add(linear_proj_resident_bytes(&gate_proj))
            .saturating_add(linear_proj_resident_bytes(&up_proj))
            .saturating_add(linear_proj_resident_bytes(&down_proj));
        let mlp = DFlash2Mlp {
            gate_proj,
            up_proj,
            down_proj,
            gate_up: None,
        };

        let input_norm = norm(
            &mut params,
            &format!("{base}.input_layernorm.weight"),
            hidden,
            config.rms_norm_eps,
        )?;
        let post_attention_norm = norm(
            &mut params,
            &format!("{base}.post_attention_layernorm.weight"),
            hidden,
            config.rms_norm_eps,
        )?;
        let attention_conv = grouped_conv_prequantized(
            &mut params,
            &mut tiled,
            &base,
            "attention_conv",
            &config,
            &mut build_proj,
        )?;
        let mlp_conv = grouped_conv_prequantized(
            &mut params,
            &mut tiled,
            &base,
            "mlp_conv",
            &config,
            &mut build_proj,
        )?;
        resident_bytes = resident_bytes
            .saturating_add(input_norm.weight().nbytes() as u64)
            .saturating_add(post_attention_norm.weight().nbytes() as u64)
            .saturating_add(attention_conv.base_kernel.nbytes() as u64)
            .saturating_add(linear_proj_resident_bytes(
                &attention_conv.kernel_projection,
            ))
            .saturating_add(mlp_conv.base_kernel.nbytes() as u64)
            .saturating_add(linear_proj_resident_bytes(&mlp_conv.kernel_projection));

        layers.push(DFlash2Layer {
            attention,
            mlp,
            input_norm,
            post_attention_norm,
            attention_conv,
            mlp_conv,
        });
        release_tiled_kquant_sources(&mut params, &mut tiled);
    }

    let predecessor_codebook = codebook_or_packed(
        &mut params,
        "candidate_selector.predecessor_codebook",
        config.vocab_size,
        config.selector_rank,
        config.selector_top_k,
        packed_codebook_plq,
    )?;
    let successor_codebook = codebook_or_packed(
        &mut params,
        "candidate_selector.successor_codebook",
        config.vocab_size,
        config.selector_rank,
        config.selector_top_k,
        packed_codebook_plq,
    )?;
    let hidden_projection = build_proj(
        &mut params,
        &mut tiled,
        "candidate_selector.hidden_projection",
        hidden,
        config.selector_rank,
    )?;
    resident_bytes = resident_bytes
        .saturating_add(
            predecessor_codebook
                .resident_weight_arrays()
                .iter()
                .map(|a| a.nbytes() as u64)
                .sum::<u64>(),
        )
        .saturating_add(
            successor_codebook
                .resident_weight_arrays()
                .iter()
                .map(|a| a.nbytes() as u64)
                .sum::<u64>(),
        )
        .saturating_add(linear_proj_resident_bytes(&hidden_projection));
    release_tiled_kquant_sources(&mut params, &mut tiled);

    let selector = CandidateSelector {
        predecessor_codebook,
        successor_codebook,
        hidden_projection,
        top_k: config.selector_top_k,
        rank: config.selector_rank,
        vocab_size: config.vocab_size,
        valid_vocab_size: config.valid_vocab_size,
        post_softcap: config.post_edge_softcap(),
    };

    if !params.is_empty() {
        let mut unexpected = params.keys().cloned().collect::<Vec<_>>();
        unexpected.sort();
        return Err(Error::from_reason(format!(
            "DFlash2 checkpoint contains unexpected tensors: {unexpected:?}"
        )));
    }

    // Materialize any still-lazy dense tensors (e.g. when loading from a lazy
    // `draft.safetensors` map) so `body_weights_materialized()` is true at load.
    fn push_if_lazy(out: &mut Vec<MxArray>, arr: &MxArray) {
        if !unsafe { sys::mlx_array_is_available(arr.as_raw_ptr()) } {
            out.push(arr.clone());
        }
    }
    fn push_proj_if_lazy(out: &mut Vec<MxArray>, proj: &LinearProj) {
        match proj {
            LinearProj::Standard(lin) => {
                push_if_lazy(out, &lin.get_weight());
                if let Some(b) = lin.get_bias() {
                    push_if_lazy(out, &b);
                }
            }
            LinearProj::Quantized(ql) => {
                push_if_lazy(out, ql.get_weight());
                push_if_lazy(out, ql.get_scales());
                if let Some(b) = ql.get_biases() {
                    push_if_lazy(out, b);
                }
                if let Some(bias) = ql.get_bias() {
                    push_if_lazy(out, bias);
                }
                if let Some(os) = ql.outer_scale() {
                    push_if_lazy(out, os);
                }
                if let Some((seg_s, seg_e)) = ql.nvfp4_seg_scales_arrays() {
                    push_if_lazy(out, seg_s);
                    push_if_lazy(out, seg_e);
                }
            }
            LinearProj::SplashTiled64Q8(_) => {}
        }
    }
    let mut owned_lazy: Vec<MxArray> = Vec::new();
    push_proj_if_lazy(&mut owned_lazy, &fc);
    push_if_lazy(&mut owned_lazy, hidden_norm.weight());
    push_if_lazy(&mut owned_lazy, final_norm.weight());
    if let Some(ref mask) = mask_embedding {
        push_if_lazy(&mut owned_lazy, mask);
    }
    for layer in &layers {
        push_if_lazy(&mut owned_lazy, layer.input_norm.weight());
        push_if_lazy(&mut owned_lazy, layer.post_attention_norm.weight());
        push_if_lazy(&mut owned_lazy, layer.attention.q_norm.weight());
        push_if_lazy(&mut owned_lazy, layer.attention.k_norm.weight());
        push_if_lazy(&mut owned_lazy, &layer.attention_conv.base_kernel);
        push_if_lazy(&mut owned_lazy, &layer.mlp_conv.base_kernel);
        push_proj_if_lazy(&mut owned_lazy, &layer.attention.q_proj);
        push_proj_if_lazy(&mut owned_lazy, &layer.attention.k_proj);
        push_proj_if_lazy(&mut owned_lazy, &layer.attention.v_proj);
        push_proj_if_lazy(&mut owned_lazy, &layer.attention.o_proj);
        push_proj_if_lazy(&mut owned_lazy, &layer.mlp.gate_proj);
        push_proj_if_lazy(&mut owned_lazy, &layer.mlp.up_proj);
        push_proj_if_lazy(&mut owned_lazy, &layer.mlp.down_proj);
        push_proj_if_lazy(&mut owned_lazy, &layer.attention_conv.kernel_projection);
        push_proj_if_lazy(&mut owned_lazy, &layer.mlp_conv.kernel_projection);
    }
    for arr in selector
        .predecessor_codebook
        .resident_weight_arrays()
        .iter()
        .chain(selector.successor_codebook.resident_weight_arrays().iter())
    {
        push_if_lazy(&mut owned_lazy, arr);
    }
    push_proj_if_lazy(&mut owned_lazy, &selector.hidden_projection);
    if !owned_lazy.is_empty() {
        let refs: Vec<&MxArray> = owned_lazy.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "dflash2_prequantized_dense")?;
    }

    let mut model = DFlash2Model {
        execution_policy,
        config,
        weight_bytes: resident_bytes,
        fc,
        hidden_norm,
        layers,
        norm: final_norm,
        selector,
        mask_embedding,
        context_kv: None,
        fusion_fingerprint_32: std::sync::OnceLock::new(),
        compiled: CompiledDraft::default(),
    };
    model.merge_projections()?;
    model.ensure_cuda_device()?;
    let weight_bytes = model.weight_bytes;
    Ok((model, weight_bytes))
}

/// Load a [`DFlash2Model`] from preloaded GGUF (or converted MLX `draft.safetensors`)
/// weight parameters without re-quantizing.
///
/// - Quantized linear projections (`{prefix}.scales`, e.g. `Q4_K` / `Q6_K`) are
///   loaded via `build_ql` with Tiled64 repacking and per-layer source release.
/// - Dense floating projections (`attention_conv.kernel_projection`,
///   `mlp_conv.kernel_projection`, `candidate_selector.hidden_projection`) stay
///   dense BF16.
/// - Sets `RoPE::traditional = traditional_rope` (`true` for GGUF interleaved
///   Q/K weights) on every layer's attention.
fn squeeze_gguf_leading_ones(arr: MxArray, target_rank: usize) -> Result<MxArray> {
    let shape = arr.shape()?;
    let mut drop_count = 0usize;
    while shape.len().saturating_sub(drop_count) > target_rank && shape[drop_count] == 1 {
        drop_count += 1;
    }
    if drop_count == 0 {
        return Ok(arr);
    }
    arr.reshape(&shape[drop_count..])
}

fn normalize_gguf_dflash2_params(params: &mut HashMap<String, MxArray>) -> Result<()> {
    // Some GGUF quantizers (e.g. Unsloth / llama-quantize) write every tensor
    // with `n_dims = 4` padded with trailing 1s in GGUF order, which reverses
    // to leading singleton axes in MLX order. Strip those leading 1s back to
    // each tensor's canonical rank without dequantizing any Q8/K-quant payload.
    let keys: Vec<String> = params.keys().cloned().collect();
    for key in keys {
        let target_rank = if key.ends_with(".base_kernel") {
            3
        } else if key == MASK_EMBEDDING_KEY
            || key == "hidden_norm.weight"
            || key == "norm.weight"
            || key.ends_with("_layernorm.weight")
            || key.ends_with("_norm.weight")
        {
            1
        } else {
            2
        };
        if let Some(arr) = params.remove(&key) {
            let normalized = squeeze_gguf_leading_ones(arr, target_rank)?;
            params.insert(key, normalized);
        }
    }
    Ok(())
}

/// Batch-read all scalar `*.scale` tensors from `params` into a host `f32` map
/// in ONE GPU evaluation + ONE D2H copy (instead of N serial `.to_float32()`
/// CUDA syncs inside `build_ql`).
fn batch_read_gguf_scalar_scales(
    params: &HashMap<String, MxArray>,
) -> Result<HashMap<String, f32>> {
    let mut keys: Vec<String> = params
        .iter()
        .filter(|(k, v)| k.ends_with(".scale") && v.size().ok() == Some(1))
        .map(|(k, _)| k.clone())
        .collect();
    if keys.is_empty() {
        return Ok(HashMap::new());
    }
    keys.sort();
    let mut parts: Vec<MxArray> = Vec::with_capacity(keys.len());
    for key in &keys {
        let arr = &params[key];
        let f32_arr = if arr.dtype()? == DType::Float32 {
            arr.clone()
        } else {
            arr.astype(DType::Float32)?
        };
        parts.push(f32_arr.reshape(&[1])?);
    }
    let packed = if let [single] = parts.as_slice() {
        single.clone()
    } else {
        MxArray::concatenate_many(parts.iter().collect(), Some(0))?
    };
    let vals = packed.to_float32()?;
    let mut out = HashMap::with_capacity(keys.len());
    for (key, val) in keys.into_iter().zip(vals.iter().copied()) {
        if !val.is_finite() {
            return Err(Error::from_reason(format!(
                "Non-finite outer scale value on '{key}'"
            )));
        }
        out.insert(key, val);
    }
    Ok(out)
}

pub fn load_dflash2_from_gguf_params(
    config: DFlash2Config,
    mut params: HashMap<String, MxArray>,
    target: &DFlash2TargetShape,
    default_plq: PerLayerQuant,
    overrides: &HashMap<String, PerLayerQuant>,
    traditional_rope: bool,
) -> Result<(DFlash2Model, u64)> {
    config.validate_target(*target)?;
    normalize_gguf_dflash2_params(&mut params)?;
    validate_prequantized_inventory(&params, &config, DraftWeightFormat::GgufPacked)?;
    let scalar_scales = batch_read_gguf_scalar_scales(&params)?;
    let mask_embedding = params.remove(MASK_EMBEDDING_KEY);
    let mut stats = GgufRequantStats::default();
    let (model, weight_bytes) = build_prequantized_dflash2_model(
        config,
        params,
        mask_embedding,
        traditional_rope,
        Some((default_plq, overrides)),
        |p, tiled, prefix, input, output| {
            build_gguf_or_dense(
                p,
                tiled,
                prefix,
                input,
                output,
                default_plq,
                overrides,
                &scalar_scales,
                &mut stats,
            )
        },
    )?;
    if stats.requantized_a4g64 > 0 || stats.requantized_nvfp4_a4g64 > 0 || stats.dense_selector_proj
    {
        tracing::info!(
            "DFlash2 GGUF load-time Metal optimization: requantized {} draft projections ({} Q8_0, {} NVFP4) to a{}g{}@t64, dense BF16 selector hidden_projection={}, resident={:.1} MiB",
            stats.requantized_a4g64 + stats.requantized_nvfp4_a4g64,
            stats.requantized_a4g64,
            stats.requantized_nvfp4_a4g64,
            DRAFT_BITS,
            DRAFT_GROUP_SIZE,
            stats.dense_selector_proj,
            weight_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    Ok((model, weight_bytes))
}

pub fn load_dflash2(path: &Path) -> Result<(DFlash2Model, u64)> {
    let (config, traditional_rope, config_json) = read_dflash2_config_details(path)?;
    let execution_policy = DraftExecutionPolicy::default_for_config(&config);
    let tensor_files = resolve_safetensors_files(path)?;
    crate::engine::persistence::prewarm_checkpoint_pages(path);
    let mut params = load_safetensors_dir(&tensor_files)?;

    let has_fractional_q4_tensors = params
        .keys()
        .any(|k| k.ends_with(".weight_packed") || k.ends_with(".weight_offset"));
    let has_modelopt_nvfp4_tensors = !has_fractional_q4_tensors
        && params
            .keys()
            .any(|k| k.ends_with(".weight_scale") || k.ends_with(".weight_scale_2"));
    let format = if has_fractional_q4_tensors || is_fractional_q4_config(&config_json) {
        DraftWeightFormat::FractionalQ4
    } else if has_modelopt_nvfp4_tensors || is_modelopt_nvfp4_config(&config_json) {
        DraftWeightFormat::ModelOptNvfp4
    } else {
        DraftWeightFormat::DenseBf16
    };

    // Structural preflight precedes the first GPU evaluation. A descriptor-
    // valid but incomplete companion must fail before any target or draft
    // state can be mutated.
    match format {
        DraftWeightFormat::DenseBf16 => validate_tensor_inventory(&params, &config)?,
        DraftWeightFormat::FractionalQ4 | DraftWeightFormat::ModelOptNvfp4 => {
            validate_prequantized_inventory(&params, &config, format)?;
        }
        DraftWeightFormat::GgufPacked => unreachable!(),
    }

    // Drop unused ModelOpt NVFP4 `*.input_scale` tensors before materializing weights
    // so we never fault/copy them onto the GPU only to discard them immediately.
    if format == DraftWeightFormat::ModelOptNvfp4 {
        params.retain(|k, _| !k.ends_with(".input_scale"));
    }

    let sidecar_mask_path = path.join("mask_embedding.safetensors");
    let mut sidecar_mask = if sidecar_mask_path.is_file() {
        if params.contains_key(MASK_EMBEDDING_KEY) {
            return Err(Error::from_reason(
                "DFlash2 checkpoint defines 'mask_embedding' in both model.safetensors and mask_embedding.safetensors",
            ));
        }
        let sidecar = load_safetensors_lazy(&sidecar_mask_path)?;
        if sidecar.len() != 1 || !sidecar.contains_key(MASK_EMBEDDING_KEY) {
            let mut keys = sidecar.keys().cloned().collect::<Vec<_>>();
            keys.sort();
            return Err(Error::from_reason(format!(
                "DFlash2 mask_embedding.safetensors must contain only '{MASK_EMBEDDING_KEY}', found {keys:?}"
            )));
        }
        if let Some(arr) = sidecar.get(MASK_EMBEDDING_KEY) {
            validate_tensor(arr, MASK_EMBEDDING_KEY, &[config.hidden_size as i64])?;
        }
        Some(sidecar)
    } else {
        None
    };

    let weight_bytes = params
        .values()
        .chain(sidecar_mask.iter().flat_map(HashMap::values))
        .fold(0u64, |total, array| {
            total.saturating_add(array.nbytes() as u64)
        });
    let arrays = params
        .values()
        .chain(sidecar_mask.iter().flat_map(HashMap::values))
        .collect::<Vec<_>>();
    let _resident = crate::array::memory::materialize_weights(&arrays)?;
    let mask_embedding = if let Some(arr) = params.remove(MASK_EMBEDDING_KEY) {
        Some(promote_cuda_device(arr)?)
    } else if let Some(mut sidecar) = sidecar_mask.take() {
        sidecar
            .remove(MASK_EMBEDDING_KEY)
            .map(promote_cuda_device)
            .transpose()?
    } else {
        None
    };

    if format == DraftWeightFormat::FractionalQ4 {
        return build_prequantized_dflash2_model(
            config,
            params,
            mask_embedding,
            traditional_rope,
            None,
            |p, _tiled, prefix, input, output| {
                build_fractional_q4_or_dense(p, prefix, input, output)
            },
        );
    }
    if format == DraftWeightFormat::ModelOptNvfp4 {
        return build_prequantized_dflash2_model(
            config,
            params,
            mask_embedding,
            traditional_rope,
            None,
            |p, _tiled, prefix, input, output| {
                build_modelopt_nvfp4_or_dense(p, prefix, input, output)
            },
        );
    }

    let hidden = config.hidden_size;
    let mut savings = 0u64;
    let fc = draft_linear(
        &mut params,
        "fc",
        hidden * config.target_layers.len(),
        hidden,
        &mut savings,
    )?;
    let hidden_norm = norm(
        &mut params,
        "hidden_norm.weight",
        hidden,
        config.rms_norm_eps,
    )?;
    let final_norm = norm(&mut params, "norm.weight", hidden, config.rms_norm_eps)?;
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for index in 0..config.num_hidden_layers {
        let base = format!("layers.{index}");
        let attention_base = format!("{base}.self_attn");
        let attention = DFlash2Attention {
            tensor_attention_enabled: execution_policy.tensor_attention(),
            q_proj: draft_linear(
                &mut params,
                &format!("{attention_base}.q_proj"),
                hidden,
                config.num_attention_heads * config.head_dim,
                &mut savings,
            )?,
            k_proj: draft_linear(
                &mut params,
                &format!("{attention_base}.k_proj"),
                hidden,
                config.num_key_value_heads * config.head_dim,
                &mut savings,
            )?,
            v_proj: draft_linear(
                &mut params,
                &format!("{attention_base}.v_proj"),
                hidden,
                config.num_key_value_heads * config.head_dim,
                &mut savings,
            )?,
            o_proj: draft_linear(
                &mut params,
                &format!("{attention_base}.o_proj"),
                config.num_attention_heads * config.head_dim,
                hidden,
                &mut savings,
            )?,
            qkv_proj: None,
            q_norm: norm(
                &mut params,
                &format!("{attention_base}.q_norm.weight"),
                config.head_dim,
                config.rms_norm_eps,
            )?,
            k_norm: norm(
                &mut params,
                &format!("{attention_base}.k_norm.weight"),
                config.head_dim,
                config.rms_norm_eps,
            )?,
            rope: RoPE::new(
                config.head_dim as i32,
                Some(traditional_rope),
                Some(config.rope_theta),
                None,
            ),
            num_heads: config.num_attention_heads as i64,
            num_kv_heads: config.num_key_value_heads as i64,
            head_dim: config.head_dim as i64,
        };
        let mlp_base = format!("{base}.mlp");
        let mlp = DFlash2Mlp {
            gate_proj: draft_linear(
                &mut params,
                &format!("{mlp_base}.gate_proj"),
                hidden,
                config.intermediate_size,
                &mut savings,
            )?,
            up_proj: draft_linear(
                &mut params,
                &format!("{mlp_base}.up_proj"),
                hidden,
                config.intermediate_size,
                &mut savings,
            )?,
            down_proj: draft_linear(
                &mut params,
                &format!("{mlp_base}.down_proj"),
                config.intermediate_size,
                hidden,
                &mut savings,
            )?,
            gate_up: None,
        };
        let input_norm = norm(
            &mut params,
            &format!("{base}.input_layernorm.weight"),
            hidden,
            config.rms_norm_eps,
        )?;
        let post_attention_norm = norm(
            &mut params,
            &format!("{base}.post_attention_layernorm.weight"),
            hidden,
            config.rms_norm_eps,
        )?;
        let attention_conv =
            grouped_conv(&mut params, &base, "attention_conv", &config, &mut savings)?;
        let mlp_conv = grouped_conv(&mut params, &base, "mlp_conv", &config, &mut savings)?;
        layers.push(DFlash2Layer {
            attention,
            mlp,
            input_norm,
            post_attention_norm,
            attention_conv,
            mlp_conv,
        });
    }
    let selector = CandidateSelector {
        predecessor_codebook: codebook(
            &mut params,
            "candidate_selector.predecessor_codebook",
            config.vocab_size,
            config.selector_rank,
            config.selector_top_k,
        )?,
        successor_codebook: codebook(
            &mut params,
            "candidate_selector.successor_codebook",
            config.vocab_size,
            config.selector_rank,
            config.selector_top_k,
        )?,
        // The diagnostic opt-in reproduces Splash's affine Q4/group64
        // selector projection for matched-source performance/acceptance A/B.
        // Ordinary loads preserve the published BF16 selector precision.
        hidden_projection: if selector_quant_enabled() {
            draft_linear(
                &mut params,
                "candidate_selector.hidden_projection",
                hidden,
                config.selector_rank,
                &mut savings,
            )?
        } else {
            dense_linear(
                &mut params,
                "candidate_selector.hidden_projection",
                hidden,
                config.selector_rank,
            )?
        },
        top_k: config.selector_top_k,
        rank: config.selector_rank,
        vocab_size: config.vocab_size,
        valid_vocab_size: config.valid_vocab_size,
        post_softcap: config.post_edge_softcap(),
    };
    if !params.is_empty() {
        let mut unexpected = params.keys().cloned().collect::<Vec<_>>();
        unexpected.sort();
        return Err(Error::from_reason(format!(
            "DFlash2 checkpoint contains unexpected tensors: {unexpected:?}"
        )));
    }
    let weight_bytes = weight_bytes.saturating_sub(savings);
    let mut model = DFlash2Model {
        execution_policy,
        config,
        weight_bytes,
        fc,
        hidden_norm,
        layers,
        norm: final_norm,
        selector,
        mask_embedding,
        context_kv: None,
        fusion_fingerprint_32: std::sync::OnceLock::new(),
        compiled: CompiledDraft::default(),
    };
    model.merge_projections()?;
    model.ensure_cuda_device()?;
    let weight_bytes = model.weight_bytes;
    Ok((model, weight_bytes))
}

#[cfg(test)]
mod dense_codebook_gating_tests {
    use super::dense_selector_codebooks_enabled;

    #[test]
    fn cuda_dense_selector_codebooks_only_enable_for_fused_kernel_shape() {
        if !crate::accelerator::cuda_ops_available() || cfg!(target_os = "macos") {
            return;
        }
        assert!(dense_selector_codebooks_enabled(256, 16));
        assert!(!dense_selector_codebooks_enabled(128, 16));
        assert!(!dense_selector_codebooks_enabled(256, 8));
        assert!(!dense_selector_codebooks_enabled(64, 4));
    }
}
