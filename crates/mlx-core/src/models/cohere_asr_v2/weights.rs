use std::collections::HashMap;
use std::path::Path;

use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};

use super::alignment::{WordBoundaryBlockWeights, WordBoundaryHead, WordTimestampHead};
use super::config::CohereAsrV2Config;

/// Quantization parameters detected from `config.json` (when loading quantized checkpoints).
#[derive(Debug, Clone)]
pub struct QuantParams {
    pub group_size: i32,
    pub bits: i32,
    pub mode: String,
}

impl Default for QuantParams {
    fn default() -> Self {
        Self {
            group_size: 64,
            bits: 4,
            mode: "affine".to_owned(),
        }
    }
}

/// Optional quantized linear companion tensors.
pub struct LinearBundle {
    pub weight: MxArray,
    pub scales: Option<MxArray>,
    pub biases: Option<MxArray>,
    pub linear_bias: Option<MxArray>,
}

/// Sanitized, BN-folded weight bundle ready to construct the fused C++ encoder,
/// fused C++ decoder, and FP32 alignment heads.
pub struct LoadedCohereWeights {
    pub model_dtype: DType,
    pub quant: QuantParams,
    /// Canonical sanitized map (used for building C++ plans and `mlx convert`).
    pub params: HashMap<String, MxArray>,
    /// Pre-folded depthwise conv `(weight, bias)` per encoder layer (`[d_enc, K, 1]`, `[d_enc]`).
    pub folded_dw_conv: Vec<(MxArray, MxArray)>,
    pub word_timestamp_head: Option<WordTimestampHead>,
    pub word_boundary_head: Option<WordBoundaryHead>,
    pub weight_bytes: u64,
}

/// Shared uniform-quantization parameter validator used by both `mlx convert`
/// and runtime checkpoint loading so conversion can never emit a bit-width or
/// mode that the Cohere-ASR v2 loader rejects.
pub fn validate_cohere_quant_params(mode: &str, bits: i32, group_size: i32) -> Result<()> {
    if !matches!(mode, "affine" | "mxfp4" | "mxfp8") {
        return Err(Error::from_reason(format!(
            "Unsupported Cohere-ASR v2 quantization mode '{mode}'. Supported uniform modes: affine, mxfp4, mxfp8."
        )));
    }
    let valid_bits = match mode {
        "affine" => matches!(bits, 2 | 3 | 4 | 6 | 8),
        "mxfp4" => bits == 4,
        "mxfp8" => bits == 8,
        _ => false,
    };
    if !valid_bits || group_size <= 0 {
        return Err(Error::from_reason(format!(
            "Unsupported Cohere-ASR v2 quantization parameters: mode='{mode}', bits={bits}, group_size={group_size}"
        )));
    }
    Ok(())
}

/// Parse and validate quantization metadata from `config.json` (`quantization` or
/// `quantization_config`). Rejects unsupported modes (`sym8`, `nvfp4`, kquant) and
/// non-uniform per-layer overrides (e.g. `mixed_4_6`) up front rather than failing
/// mid-inference on the first matmul.
pub fn parse_quant_params(config: &CohereAsrV2Config) -> Result<QuantParams> {
    let Some(val) = config.quantization.as_ref() else {
        return Ok(QuantParams::default());
    };
    let Some(obj) = val.as_object() else {
        return Err(Error::from_reason(
            "Cohere-ASR v2 quantization metadata must be a JSON object",
        ));
    };
    let group_size = obj
        .get("group_size")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(64);
    let bits = obj
        .get("bits")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(4);
    let mode = obj
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("affine")
        .to_owned();

    validate_cohere_quant_params(&mode, bits, group_size)?;

    // Reject mixed-bit / per-layer object overrides that differ from the uniform top-level config.
    // Boolean `false` entries (dense-skipped modules such as alignment heads) are allowed.
    for (k, v) in obj {
        if matches!(k.as_str(), "group_size" | "bits" | "mode" | "quant_method") {
            continue;
        }
        if let Some(sub) = v.as_object() {
            let sub_bits = sub
                .get("bits")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .unwrap_or(bits);
            let sub_gs = sub
                .get("group_size")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .unwrap_or(group_size);
            let sub_mode = sub
                .get("mode")
                .and_then(|x| x.as_str())
                .unwrap_or(mode.as_str());
            if sub_bits != bits || sub_gs != group_size || sub_mode != mode.as_str() {
                return Err(Error::from_reason(format!(
                    "Unsupported mixed-precision Cohere-ASR v2 layer override '{k}' (bits={sub_bits}, group_size={sub_gs}, mode='{sub_mode}' vs top-level bits={bits}, group_size={group_size}, mode='{mode}'). Only uniform quantization is supported."
                )));
            }
        }
    }

    Ok(QuantParams {
        group_size,
        bits,
        mode,
    })
}

/// Map a raw HuggingFace NeMo, Transformers, or MLX-community tensor key to the
/// canonical MLX-community key schema used internally by `cohere_asr_v2`.
///
/// Returns `None` for keys that must be ignored (`preprocessor.featurizer.*`,
/// `*.num_batches_tracked`, duplicate tied `lm_head.weight`).
pub fn canonicalize_key(raw: &str) -> Option<String> {
    if raw.starts_with("preprocessor.") || raw.ends_with(".num_batches_tracked") {
        return None;
    }

    // Subsampler
    if let Some(rest) = raw.strip_prefix("encoder.pre_encode.conv.") {
        return Some(format!("model.encoder.subsampler.layers.{rest}"));
    }
    if let Some(rest) = raw.strip_prefix("encoder.pre_encode.out.") {
        return Some(format!("model.encoder.subsampler.linear.{rest}"));
    }

    // Encoder final norm
    if let Some(rest) = raw.strip_prefix("encoder.final_norm.") {
        return Some(format!("model.encoder.out_norm.{rest}"));
    }

    // Encoder layers (NeMo layout)
    if let Some(rest) = raw.strip_prefix("encoder.layers.") {
        let mapped = rest
            .replace(".self_attn.linear_q.", ".self_attn.q_proj.")
            .replace(".self_attn.linear_k.", ".self_attn.k_proj.")
            .replace(".self_attn.linear_v.", ".self_attn.v_proj.")
            .replace(".self_attn.linear_out.", ".self_attn.o_proj.")
            .replace(".conv.batch_norm.", ".conv.norm.");
        return Some(format!("model.encoder.layers.{mapped}"));
    }

    // Decoder bridge (NeMo or Transformers layout)
    if let Some(rest) = raw.strip_prefix("transf_decoder._decoder.encoder_bridge.") {
        return Some(format!("model.decoder.proj.{rest}"));
    }
    if let Some(rest) = raw.strip_prefix("model.multi_modal_projector.linear.") {
        return Some(format!("model.decoder.proj.{rest}"));
    }

    // Decoder embedding & norms & layers (NeMo layout)
    if let Some(rest) = raw.strip_prefix("transf_decoder._decoder.embedding.token_embedding.") {
        return Some(format!("model.decoder.embed_tokens.{rest}"));
    }
    if let Some(rest) = raw.strip_prefix("transf_decoder._decoder.final_norm.") {
        return Some(format!("model.decoder.norm.{rest}"));
    }
    if let Some(rest) = raw.strip_prefix("transf_decoder._decoder.layers.") {
        let mapped = rest
            .replace(".self_norm.", ".input_layernorm.")
            .replace(".cross_norm.", ".post_attention_layernorm.")
            .replace(".ffn_norm.", ".final_layernorm.")
            .replace(".self_attention.", ".self_attn.")
            .replace(".cross_attention.", ".encoder_attn.")
            .replace(".ffn.", ".mlp.");
        return Some(format!("model.decoder.layers.{mapped}"));
    }

    // Alignment CTC head (NeMo or Transformers layout)
    if let Some(rest) = raw.strip_prefix("aux_ctc.heads.") {
        let mapped = rest.replace(".net.1.", ".");
        return Some(format!("word_timestamp_head.{mapped}"));
    }
    if let Some(rest) = raw.strip_prefix("alignment_head.word_timestamp_head.") {
        return Some(format!("word_timestamp_head.{rest}"));
    }

    // Alignment boundary head (NeMo or Transformers layout)
    if let Some(rest) = raw.strip_prefix("aux_ctc.boundary_head.") {
        if let Some(r) = rest.strip_prefix("enc_proj.") {
            return Some(format!("word_boundary_head.encoder_projection.{r}"));
        }
        if rest == "sub" {
            return Some("word_boundary_head.subframe_embeddings".to_owned());
        }
        if let Some(r) = rest.strip_prefix("mel_proj.") {
            return Some(format!("word_boundary_head.mel_projection.{r}"));
        }
        if let Some(r) = rest.strip_prefix("out.") {
            return Some(format!("word_boundary_head.classifier.{r}"));
        }
        if let Some(r) = rest.strip_prefix("blocks.") {
            let mapped = r.replace(".pw.", ".pointwise_conv.");
            return Some(format!("word_boundary_head.blocks.{mapped}"));
        }
    }
    if let Some(rest) = raw.strip_prefix("alignment_head.projector.") {
        return Some(format!("word_boundary_head.{rest}"));
    }
    if let Some(rest) = raw.strip_prefix("alignment_head.word_boundary_head.") {
        return Some(format!("word_boundary_head.{rest}"));
    }

    // Ignore duplicate tied lm_head if present.
    if raw == "lm_head.weight" || raw == "proj_out.weight" {
        return None;
    }

    Some(raw.to_owned())
}

/// Detect whether raw checkpoint keys come from HuggingFace NeMo / PyTorch layout
/// (which requires transposing 4D Conv2d `[O,I,kH,kW]` -> `[O,kH,kW,I]` and
/// 3D Conv1d `[O,I,K]` -> `[O,K,I]`).
pub fn is_pytorch_layout(raw_keys: &HashMap<String, MxArray>) -> bool {
    raw_keys.keys().any(|k| {
        k.starts_with("encoder.pre_encode.")
            || k.starts_with("transf_decoder.")
            || k.starts_with("aux_ctc.")
            || k.starts_with("alignment_head.")
            || k.starts_with("model.multi_modal_projector.")
    })
}

/// Sanitize a checkpoint parameter map into canonical MLX keys and MLX conv
/// layouts (idempotent across raw HF NeMo, Transformers, and MLX-community
/// checkpoints). Optionally casts alignment head weights to `Float32`.
pub fn sanitize_weights(
    raw: HashMap<String, MxArray>,
    cast_alignment_to_f32: bool,
) -> Result<HashMap<String, MxArray>> {
    let pytorch_layout = is_pytorch_layout(&raw);
    let mut sanitized = HashMap::with_capacity(raw.len());

    for (raw_key, mut arr) in raw {
        let Some(key) = canonicalize_key(&raw_key) else {
            continue;
        };

        let is_alignment =
            key.starts_with("word_timestamp_head.") || key.starts_with("word_boundary_head.");

        if key.ends_with(".weight") {
            let ndim = arr.ndim()?;
            if ndim == 4 && pytorch_layout && key.starts_with("model.encoder.subsampler.layers.") {
                // PyTorch [O, I, kH, kW] -> MLX [O, kH, kW, I]
                arr = arr.transpose(Some(&[0, 2, 3, 1]))?;
            } else if ndim == 3 && pytorch_layout {
                // PyTorch [O, I, K] -> MLX [O, K, I]
                arr = arr.transpose(Some(&[0, 2, 1]))?;
            }
        }

        if cast_alignment_to_f32 && is_alignment && arr.dtype()? != DType::Float32 {
            arr = arr.astype(DType::Float32)?;
        }

        if sanitized.insert(key.clone(), arr).is_some() {
            return Err(Error::from_reason(format!(
                "Cohere-ASR v2 weight sanitization produced duplicate key '{key}' (from '{raw_key}')"
            )));
        }
    }

    Ok(sanitized)
}

/// Squeeze a `k=1` Conv1d weight (`[O, 1, I]` or `[O, I, 1]` or `[O, I]`) into 2D `[O, I]`
/// so pointwise Conformer convolutions run via fast GEMM / quantized matmul.
pub fn squeeze_k1_weight(arr: &MxArray, name: &str) -> Result<MxArray> {
    let shape = arr.shape()?;
    match shape.as_ref() {
        [_, _] => Ok(arr.clone()),
        [o, 1, i] => arr.reshape(&[*o, *i]),
        [o, i, 1] => arr.reshape(&[*o, *i]),
        other => Err(Error::from_reason(format!(
            "Cohere-ASR v2 '{name}': expected 2D or k=1 3D weight, got {other:?}"
        ))),
    }
}

/// Fold eval-mode `BatchNorm1d` (`eps = 1e-5`) into `depthwise_conv.{weight, bias}`
/// in Float32, casting back to `target_dtype`.
///
/// Mathematically identical to `BatchNorm1d(DepthwiseConv1d(x))`:
///   `scale = bn_w / sqrt(bn_var + 1e-5)`
///   `w_folded[c, k, 0] = dw_w[c, k, 0] * scale[c]`
///   `b_folded[c]       = (dw_b[c] - bn_mean[c]) * scale[c] + bn_b[c]`
pub fn fold_depthwise_batchnorm(
    dw_w: &MxArray,
    dw_b: &MxArray,
    bn_w: &MxArray,
    bn_b: &MxArray,
    bn_mean: &MxArray,
    bn_var: &MxArray,
    target_dtype: DType,
) -> Result<(MxArray, MxArray)> {
    let to_f32 = |a: &MxArray| -> Result<MxArray> {
        if a.dtype()? == DType::Float32 {
            Ok(a.clone())
        } else {
            a.astype(DType::Float32)
        }
    };
    let dw_w_f = to_f32(dw_w)?;
    let dw_b_f = to_f32(dw_b)?;
    let bn_w_f = to_f32(bn_w)?;
    let bn_b_f = to_f32(bn_b)?;
    let bn_mean_f = to_f32(bn_mean)?;
    let bn_var_f = to_f32(bn_var)?;

    let denom = bn_var_f.add_scalar(1e-5)?.sqrt()?;
    let scale = bn_w_f.div(&denom)?;
    let channels = scale.shape_at(0)?;
    let scale_3d = scale.reshape(&[channels, 1, 1])?;

    let w_folded = dw_w_f.mul(&scale_3d)?;
    let b_folded = dw_b_f.sub(&bn_mean_f)?.mul(&scale)?.add(&bn_b_f)?;

    let w_out = if target_dtype == DType::Float32 {
        w_folded
    } else {
        w_folded.astype(target_dtype)?
    };
    let b_out = if target_dtype == DType::Float32 {
        b_folded
    } else {
        b_folded.astype(target_dtype)?
    };
    Ok((w_out, b_out))
}

fn require_param<'a>(params: &'a HashMap<String, MxArray>, key: &str) -> Result<&'a MxArray> {
    params.get(key).ok_or_else(|| {
        Error::from_reason(format!(
            "Cohere-ASR v2 checkpoint is missing required tensor '{key}'"
        ))
    })
}

/// Evaluate a slice of arrays in chunks of 64 to keep Metal/CUDA peak staging memory small.
fn eval_chunks(arrays: &[&MxArray]) -> Result<()> {
    const CHUNK: usize = 64;
    for chunk in arrays.chunks(CHUNK) {
        MxArray::eval_arrays(chunk)?;
    }
    Ok(())
}

/// Load and sanitize all weights from a checkpoint directory (raw HF NeMo,
/// `mlx-community`, or `mlx convert` output), fold BatchNorm1d into depthwise
/// convs, build FP32 alignment heads, and compute resident byte footprint.
pub fn load_cohere_weights(
    model_dir: &Path,
    config: &CohereAsrV2Config,
) -> Result<LoadedCohereWeights> {
    let raw = crate::engine::persistence::load_all_safetensors(model_dir, false)?;
    let mut params = sanitize_weights(raw, true)?;

    // Ensure encoder pw1/pw2 are squeezed to 2D [O, I] (for fast GEMM / quantized matmul).
    let num_enc_layers = config.encoder_config.num_hidden_layers;
    for i in 0..num_enc_layers {
        for suffix in ["conv.pointwise_conv1.weight", "conv.pointwise_conv2.weight"] {
            let key = format!("model.encoder.layers.{i}.{suffix}");
            if let Some(arr) = params.get(&key) {
                let squeezed = squeeze_k1_weight(arr, &key)?;
                params.insert(key, squeezed);
            }
        }
    }

    let model_dtype = require_param(&params, "model.encoder.out_norm.weight")?.dtype()?;
    let quant = parse_quant_params(config)?;

    // Fold BatchNorm1d into depthwise_conv once at load time (48 fewer runtime kernels!).
    let mut folded_dw_conv = Vec::with_capacity(num_enc_layers);
    for i in 0..num_enc_layers {
        let prefix = format!("model.encoder.layers.{i}.conv");
        let dw_w = require_param(&params, &format!("{prefix}.depthwise_conv.weight"))?;
        let dw_b = require_param(&params, &format!("{prefix}.depthwise_conv.bias"))?;
        let bn_w = require_param(&params, &format!("{prefix}.norm.weight"))?;
        let bn_b = require_param(&params, &format!("{prefix}.norm.bias"))?;
        let bn_mean = require_param(&params, &format!("{prefix}.norm.running_mean"))?;
        let bn_var = require_param(&params, &format!("{prefix}.norm.running_var"))?;
        folded_dw_conv.push(fold_depthwise_batchnorm(
            dw_w,
            dw_b,
            bn_w,
            bn_b,
            bn_mean,
            bn_var,
            model_dtype,
        )?);
    }

    // Build optional FP32 alignment heads if present in config and checkpoint.
    let (word_timestamp_head, word_boundary_head) = if let Some(align_cfg) =
        config.alignment_head_config.as_ref()
    {
        let ts_w_key = format!(
            "word_timestamp_head.{}.weight",
            align_cfg.word_timestamp_layer
        );
        let ts_b_key = format!(
            "word_timestamp_head.{}.bias",
            align_cfg.word_timestamp_layer
        );
        let ts_head = if let (Some(w), Some(b)) = (params.get(&ts_w_key), params.get(&ts_b_key)) {
            Some(WordTimestampHead::from_weights(w, b)?)
        } else {
            None
        };

        let bnd_head = if params.contains_key("word_boundary_head.encoder_projection.weight") {
            let enc_w = require_param(&params, "word_boundary_head.encoder_projection.weight")?;
            let enc_b = require_param(&params, "word_boundary_head.encoder_projection.bias")?;
            let sub = require_param(&params, "word_boundary_head.subframe_embeddings")?;
            let mel_w = require_param(&params, "word_boundary_head.mel_projection.weight")?;
            let mel_b = require_param(&params, "word_boundary_head.mel_projection.bias")?;
            let cls_w = require_param(&params, "word_boundary_head.classifier.weight")?;
            let cls_b = require_param(&params, "word_boundary_head.classifier.bias")?;

            let mut block_weights = Vec::with_capacity(align_cfg.word_boundary_dilations.len());
            for (b_idx, &dilation) in align_cfg.word_boundary_dilations.iter().enumerate() {
                let p = format!("word_boundary_head.blocks.{b_idx}");
                block_weights.push(WordBoundaryBlockWeights {
                    norm_weight: require_param(&params, &format!("{p}.norm.weight"))?,
                    norm_bias: require_param(&params, &format!("{p}.norm.bias"))?,
                    conv_weight: require_param(&params, &format!("{p}.conv.weight"))?,
                    conv_bias: require_param(&params, &format!("{p}.conv.bias"))?,
                    pointwise_weight: require_param(
                        &params,
                        &format!("{p}.pointwise_conv.weight"),
                    )?,
                    pointwise_bias: require_param(&params, &format!("{p}.pointwise_conv.bias"))?,
                    dilation,
                });
            }
            Some(WordBoundaryHead::from_weights(
                enc_w,
                enc_b,
                sub,
                mel_w,
                mel_b,
                &block_weights,
                cls_w,
                cls_b,
                config.encoder_config.num_mel_bins,
                config.encoder_config.subsampling_factor,
                align_cfg.hidden_size,
                align_cfg.kernel_size,
            )?)
        } else {
            None
        };
        (ts_head, bnd_head)
    } else {
        (None, None)
    };

    // Materialize folded DW convs, alignment head weights, and transposed/cast params in chunks.
    let mut to_eval: Vec<&MxArray> = Vec::with_capacity(params.len() + folded_dw_conv.len() * 2);
    for (w, b) in &folded_dw_conv {
        to_eval.push(w);
        to_eval.push(b);
    }
    if let Some(ref ts_head) = word_timestamp_head {
        ts_head.collect_eval_arrays(&mut to_eval);
    }
    if let Some(ref bnd_head) = word_boundary_head {
        bnd_head.collect_eval_arrays(&mut to_eval);
    }
    for arr in params.values() {
        to_eval.push(arr);
    }
    eval_chunks(&to_eval)?;

    // Estimate resident GPU bytes for cache limit accounting.
    let mut weight_bytes: u64 = 0;
    for arr in params.values() {
        if let (Ok(size), Ok(dt)) = (arr.size(), arr.dtype()) {
            let elem_bytes: u64 = match dt {
                DType::Float32 | DType::Int32 | DType::Uint32 => 4,
                DType::Float16 | DType::BFloat16 => 2,
                DType::Uint8 | DType::Int8 => 1,
            };
            weight_bytes = weight_bytes.saturating_add(size.saturating_mul(elem_bytes));
        }
    }

    Ok(LoadedCohereWeights {
        model_dtype,
        quant,
        params,
        folded_dw_conv,
        word_timestamp_head,
        word_boundary_head,
        weight_bytes,
    })
}
