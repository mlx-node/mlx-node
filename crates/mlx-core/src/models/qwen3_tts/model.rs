use super::{
    codec::{CodecDecoder, CodecState},
    config::{CodecConfig, ModelConfig, TransformerConfig, read_json},
    tokenizer::TextTokenizer,
    transformer::{AttentionState, Decoder, DecoderLayer, FastLinear},
    voices::{Limits, VoiceKey, VoiceStore},
    weights::{Weights, eval_chunks},
};
use crate::{
    array::{DType, MxArray},
    nn::{Activations, Embedding, Linear},
    sampling::{
        explicit_key_array, explicit_keys_batch, sample_logits_with_key, sample_talker_logits,
    },
    transformer::KVCache,
};
use napi::{Error, Result};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    borrow::Cow,
    ffi::CString,
    path::Path,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

#[derive(Default, Clone, Deserialize)]
pub struct Options {
    pub voice: Option<String>,
    pub voice_description: Option<String>,
    pub instruct: Option<String>,
    pub language: Option<String>,
    pub prepared_voice_id: Option<String>,
    pub temperature: Option<f64>,
    pub top_k: Option<i32>,
    pub top_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub seed: Option<u32>,
    pub max_frames: Option<usize>,
    pub chunk_frames: Option<usize>,
    pub buffer_chunks: Option<usize>,
    #[serde(default)]
    pub suppress_bootstrap_silence: bool,
}
#[derive(Clone, Deserialize)]
#[doc(hidden)]
pub struct GenerationConfig {
    pub do_sample: bool,
    pub temperature: f64,
    pub top_k: i32,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub max_new_tokens: usize,
}
#[doc(hidden)]
pub fn sampling_temperature(override_value: Option<f64>, configured: f64, enabled: bool) -> f64 {
    override_value.unwrap_or(if enabled { configured } else { 0. })
}

pub struct VoiceCondition {
    pub speaker: MxArray,
    pub codes: MxArray,
    text: Vec<i32>,
    codec_prefix: CodecState,
}
impl VoiceCondition {
    fn nbytes(&self) -> u64 {
        (self.speaker.nbytes() + self.codes.nbytes() + std::mem::size_of_val(&self.text[..])) as u64
            + self.codec_prefix.nbytes()
    }
}
// Each prepared voice retains a speaker embedding, codec codes and a
// materialized codec prefix, so voice ids are bounded FIFO and the content
// cache is bounded by entries and allocated bytes.
const VOICE_LIMITS: Limits = Limits {
    ids: 8,
    entries: 256,
    bytes: 64 * 1024 * 1024,
};
/// Every input that changes a prepared condition; model and its config are
/// instance scoped.
fn voice_key(audio: &[f32], sample_rate: u32, transcript: &str) -> VoiceKey {
    let mut hasher = Sha256::new();
    hasher.update(sample_rate.to_le_bytes());
    hasher.update((transcript.len() as u64).to_le_bytes());
    hasher.update(transcript.as_bytes());
    let mut bytes = Vec::with_capacity(4096 * 4);
    for chunk in audio.chunks(4096) {
        bytes.clear();
        bytes.extend(chunk.iter().flat_map(|x| x.to_le_bytes()));
        hasher.update(&bytes);
    }
    hasher.finalize().into()
}
/// Up-front talker KV reservation and growth-slab granularity (~160 s of
/// audio, ~215 MiB of KV): generation longer than the horizon grows the cache
/// at this step instead of holding the full bound turn-long.
const RESERVE_HORIZON_FRAMES: usize = 2048;

/// Safe RAII owner of `mlx_qwen3_tts_predictor_plan`, executing all
/// `num_code_groups - 1` CodePredictor autoregressive steps in a single C++
/// FFI call with pre-allocated in-place KV buffers (`mlx_kv_store_rows`,
/// eliminating 140 Concatenate dispatches per frame).
struct PredictorFusedPlan {
    ptr: *mut mlx_sys::mlx_qwen3_tts_predictor_plan,
    num_layers: usize,
    num_code_groups: usize,
}

// SAFETY: `mlx_qwen3_tts_predictor_plan` owns immutable MLX arrays and is only
// accessed through `const mlx_qwen3_tts_predictor_plan*` in
// `mlx_qwen3_tts_code_predictor_step`; destruction runs exclusively on Drop.
unsafe impl Send for PredictorFusedPlan {}

impl Drop for PredictorFusedPlan {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { mlx_sys::mlx_qwen3_tts_predictor_plan_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

impl PredictorFusedPlan {
    #[allow(clippy::too_many_arguments)]
    fn create(
        w: &Weights,
        prefix: &str,
        head_prefix: &str,
        proj_prefix: Option<&str>,
        num_code_groups: usize,
        p: &super::config::PredictorConfig,
        codec_embedding_w: &MxArray,
        residual_embedding_ws: &[MxArray],
        projected_codec_w: Option<&MxArray>,
        projected_res_ws: &[MxArray],
        projected_codec_input_dtype: Option<DType>,
    ) -> Result<Option<Self>> {
        let c = &p.transformer;
        if c.attention_bias
            || c.sliding_window.is_some()
            || c.hidden_act != "silu"
            || c.num_hidden_layers == 0
            || num_code_groups < 2
        {
            return Ok(None);
        }
        let num_layers = c.num_hidden_layers;
        let num_steps = num_code_groups - 1;
        if residual_embedding_ws.len() != num_steps {
            return Ok(None);
        }
        if !projected_res_ws.is_empty() && projected_res_ws.len() != num_steps.saturating_sub(1) {
            return Ok(None);
        }

        let mut layer_weights: Vec<Option<MxArray>> = Vec::with_capacity(num_layers * 11);
        let mut layer_scales: Vec<Option<MxArray>> = Vec::with_capacity(num_layers * 7);
        let mut layer_biases: Vec<Option<MxArray>> = Vec::with_capacity(num_layers * 7);

        for i in 0..num_layers {
            let lp = format!("{prefix}.layers.{i}");
            let a = format!("{lp}.self_attn");
            let m = format!("{lp}.mlp");
            let proj_names = [
                format!("{a}.q_proj"),
                format!("{a}.k_proj"),
                format!("{a}.v_proj"),
                format!("{a}.o_proj"),
                format!("{m}.gate_proj"),
                format!("{m}.up_proj"),
                format!("{m}.down_proj"),
            ];
            for name in &proj_names {
                if w.optional(&format!("{name}.bias")).is_some() {
                    return Ok(None);
                }
            }
            // Order: [in_norm, post_norm, q, k, v, o, q_norm, k_norm, gate, up, down]
            layer_weights.push(Some(w.get(&format!("{lp}.input_layernorm.weight"))?));
            layer_weights.push(Some(
                w.get(&format!("{lp}.post_attention_layernorm.weight"))?,
            ));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[0]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[1]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[2]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[3]))?));
            layer_weights.push(Some(w.get(&format!("{a}.q_norm.weight"))?));
            layer_weights.push(Some(w.get(&format!("{a}.k_norm.weight"))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[4]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[5]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[6]))?));

            for name in &proj_names {
                layer_scales.push(w.optional(&format!("{name}.scales")));
                layer_biases.push(w.optional(&format!("{name}.biases")));
            }
        }

        let final_norm_w = w.get(&format!("{prefix}.norm.weight"))?;

        let mut head_weights: Vec<MxArray> = Vec::with_capacity(num_steps);
        let mut head_biases: Vec<Option<MxArray>> = Vec::with_capacity(num_steps);
        let mut head_scales: Vec<Option<MxArray>> = Vec::with_capacity(num_steps);
        let mut head_qbiases: Vec<Option<MxArray>> = Vec::with_capacity(num_steps);
        for i in 0..num_steps {
            let hp = format!("{head_prefix}.{i}");
            head_weights.push(w.get(&format!("{hp}.weight"))?);
            head_biases.push(w.optional(&format!("{hp}.bias")));
            head_scales.push(w.optional(&format!("{hp}.scales")));
            head_qbiases.push(w.optional(&format!("{hp}.biases")));
        }

        let (proj_w, proj_b, proj_s, proj_qb) = if let Some(pp) = proj_prefix {
            (
                Some(w.get(&format!("{pp}.weight"))?),
                w.optional(&format!("{pp}.bias")),
                w.optional(&format!("{pp}.scales")),
                w.optional(&format!("{pp}.biases")),
            )
        } else {
            (None, None, None, None)
        };

        let any_layer_scales = layer_scales.iter().any(Option::is_some);
        let any_layer_biases = layer_biases.iter().any(Option::is_some);
        let any_head_biases = head_biases.iter().any(Option::is_some);
        let any_head_scales = head_scales.iter().any(Option::is_some);
        let any_head_qbiases = head_qbiases.iter().any(Option::is_some);
        let any_quant = any_layer_scales || any_head_scales || proj_s.is_some();

        let (quant_group_size, quant_bits, quant_mode_cstr) = if any_quant {
            let q = w.quant().ok_or_else(|| {
                Error::from_reason("Packed TTS weight without quantization metadata")
            })?;
            let mode = CString::new(q.mode.as_str())
                .map_err(|_| Error::from_reason("Invalid TTS quantization mode string"))?;
            (q.group_size, q.bits, Some(mode))
        } else {
            (0, 0, None)
        };

        let lw_ptrs: Vec<*mut mlx_sys::mlx_array> = layer_weights
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let ls_ptrs: Vec<*mut mlx_sys::mlx_array> = layer_scales
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let lb_ptrs: Vec<*mut mlx_sys::mlx_array> = layer_biases
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let hw_ptrs: Vec<*mut mlx_sys::mlx_array> =
            head_weights.iter().map(MxArray::as_raw_ptr).collect();
        let hb_ptrs: Vec<*mut mlx_sys::mlx_array> = head_biases
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let hs_ptrs: Vec<*mut mlx_sys::mlx_array> = head_scales
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let hqb_ptrs: Vec<*mut mlx_sys::mlx_array> = head_qbiases
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let res_ptrs: Vec<*mut mlx_sys::mlx_array> = residual_embedding_ws
            .iter()
            .map(MxArray::as_raw_ptr)
            .collect();
        let proj_res_ptrs: Vec<*mut mlx_sys::mlx_array> =
            projected_res_ws.iter().map(MxArray::as_raw_ptr).collect();

        let plan_ptr = unsafe {
            mlx_sys::mlx_qwen3_tts_predictor_plan_create(
                lw_ptrs.as_ptr(),
                if any_layer_scales {
                    ls_ptrs.as_ptr()
                } else {
                    ptr::null()
                },
                if any_layer_biases {
                    lb_ptrs.as_ptr()
                } else {
                    ptr::null()
                },
                quant_group_size,
                quant_bits,
                quant_mode_cstr.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                num_layers as i32,
                final_norm_w.as_raw_ptr(),
                c.hidden_size as i32,
                c.num_attention_heads as i32,
                c.num_key_value_heads as i32,
                c.head_dim as i32,
                c.intermediate_size as i32,
                c.rope_theta as f32,
                c.rms_norm_eps as f32,
                num_code_groups as i32,
                p.vocab_size as i32,
                hw_ptrs.as_ptr(),
                if any_head_biases {
                    hb_ptrs.as_ptr()
                } else {
                    ptr::null()
                },
                if any_head_scales {
                    hs_ptrs.as_ptr()
                } else {
                    ptr::null()
                },
                if any_head_qbiases {
                    hqb_ptrs.as_ptr()
                } else {
                    ptr::null()
                },
                proj_w.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr),
                proj_b.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr),
                proj_s.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr),
                proj_qb
                    .as_ref()
                    .map_or(ptr::null_mut(), MxArray::as_raw_ptr),
                codec_embedding_w.as_raw_ptr(),
                res_ptrs.as_ptr(),
                projected_codec_w.map_or(ptr::null_mut(), MxArray::as_raw_ptr),
                if proj_res_ptrs.is_empty() {
                    ptr::null()
                } else {
                    proj_res_ptrs.as_ptr()
                },
                projected_codec_input_dtype.map_or(-1, |dt| dt as i32),
            )
        };
        if plan_ptr.is_null() {
            return Ok(None);
        }
        Ok(Some(Self {
            ptr: plan_ptr,
            num_layers,
            num_code_groups,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        hidden: &MxArray,
        tok0: &MxArray,
        keys: &MxArray,
        temperature: f64,
        top_k: i32,
        top_p: f64,
        states: &mut [AttentionState],
    ) -> Result<(MxArray, MxArray)> {
        if states.len() != self.num_layers {
            return Err(Error::from_reason(format!(
                "CodePredictor fused plan expected {} layers, got {}",
                self.num_layers,
                states.len()
            )));
        }
        let kv_k_in: Vec<*mut mlx_sys::mlx_array> = states
            .iter()
            .map(|s| s.kv.keys_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let kv_v_in: Vec<*mut mlx_sys::mlx_array> = states
            .iter()
            .map(|s| {
                s.kv.values_ref()
                    .map_or(ptr::null_mut(), MxArray::as_raw_ptr)
            })
            .collect();
        let mut out_k = vec![ptr::null_mut(); self.num_layers];
        let mut out_v = vec![ptr::null_mut(); self.num_layers];
        let mut out_all = ptr::null_mut();
        let mut out_embed = ptr::null_mut();

        let ok = unsafe {
            mlx_sys::mlx_qwen3_tts_code_predictor_step(
                self.ptr,
                hidden.as_raw_ptr(),
                tok0.as_raw_ptr(),
                keys.as_raw_ptr(),
                kv_k_in.as_ptr(),
                kv_v_in.as_ptr(),
                /*kv_buffers_exclusive=*/ true,
                temperature as f32,
                top_k,
                top_p as f32,
                &mut out_all,
                &mut out_embed,
                out_k.as_mut_ptr(),
                out_v.as_mut_ptr(),
            )
        };
        if !ok {
            return Err(Error::from_reason(
                "mlx_qwen3_tts_code_predictor_step failed",
            ));
        }

        // Wrap every owned handle immediately so early error returns cannot leak.
        let all = MxArray::from_handle(out_all, "code_predictor:all_codes")?;
        let embed = MxArray::from_handle(out_embed, "code_predictor:summed_embed")?;
        let mut new_ks = Vec::with_capacity(self.num_layers);
        let mut new_vs = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            new_ks.push(MxArray::from_handle(out_k[i], "code_predictor:kv_k")?);
            new_vs.push(MxArray::from_handle(out_v[i], "code_predictor:kv_v")?);
        }
        let offset = self.num_code_groups as i32;
        for ((state, k), v) in states.iter_mut().zip(new_ks).zip(new_vs) {
            state.kv.set_keys(k);
            state.kv.set_values(v);
            state.kv.set_offset(offset);
            state.position = self.num_code_groups;
        }
        Ok((all, embed))
    }
}

#[doc(hidden)]
pub struct EagerCodePredictor {
    decoder: Decoder,
    /// Pre-projected `small_to_mtp_projection(codec_embedding)` for 1.7B models
    /// computed at `step0_proj_dtype` with Float32 matmul accumulation, rounded
    /// to the dense matmul result dtype before adding the original bias, and
    /// cast to `decoder.dtype`.
    #[doc(hidden)]
    pub projected_codec_embedding: Option<Embedding>,
    /// Pre-projected `small_to_mtp_projection(residual_embeddings[i])` for
    /// `i = 0..num_code_groups - 2` on 1.7B models (saves 14 GEMVs + 59 MB DRAM
    /// per frame).
    #[doc(hidden)]
    pub projected_residual_embeddings: Vec<Embedding>,
    #[doc(hidden)]
    pub projection: Option<FastLinear>,
    heads: Vec<FastLinear>,
    step0_proj_dtype: Option<DType>,
}

enum PredictorBackend {
    Fused(PredictorFusedPlan),
    Eager(Box<EagerCodePredictor>),
}

#[doc(hidden)]
pub struct CodePredictor {
    backend: PredictorBackend,
    /// Shallow MLX array handle shared with `PredictorFusedPlan` (zero copy),
    /// also used directly by `NativeModel::codec_embed` and `prepare_icl`.
    #[doc(hidden)]
    pub codec_embedding: Embedding,
    /// Shallow MLX array handles shared with `PredictorFusedPlan` (zero copy),
    /// also used directly by `NativeModel::prepare_icl`.
    residual_embeddings: Vec<Embedding>,
    num_layers: usize,
    num_code_groups: usize,
    vocab_size: usize,
}

#[doc(hidden)]
pub fn arrays_nbytes<'a>(arrays: impl IntoIterator<Item = &'a MxArray>) -> Result<u64> {
    arrays.into_iter().try_fold(0u64, |sum, arr| {
        Ok(sum + arr.size()? * arr.dtype()?.byte_size() as u64)
    })
}

/// Result dtype of `mlx::core::matmul(lhs, rhs)` under MLX type promotion rules.
#[doc(hidden)]
pub fn dense_matmul_dtype(lhs: DType, rhs: DType) -> DType {
    match (lhs, rhs) {
        (DType::Float16, DType::Float16) => DType::Float16,
        (DType::BFloat16, DType::BFloat16) => DType::BFloat16,
        (DType::Float16, DType::Int32 | DType::Uint32 | DType::Uint8 | DType::Int8)
        | (DType::Int32 | DType::Uint32 | DType::Uint8 | DType::Int8, DType::Float16) => {
            DType::Float16
        }
        (DType::BFloat16, DType::Int32 | DType::Uint32 | DType::Uint8 | DType::Int8)
        | (DType::Int32 | DType::Uint32 | DType::Uint8 | DType::Int8, DType::BFloat16) => {
            DType::BFloat16
        }
        _ => DType::Float32,
    }
}

/// Pre-transpose a dense projection weight in Float32 once so multiple embedding
/// tables can share it without repeating the cast + transpose.
#[doc(hidden)]
pub fn dense_projection_wt_f32(proj: &FastLinear) -> Result<MxArray> {
    let w = proj.get_weight();
    let w_f32 = if w.dtype()? == DType::Float32 {
        w
    } else {
        w.astype(DType::Float32)?
    };
    w_f32.transpose(Some(&[1, 0]))
}

/// Pre-project an embedding table through `proj` and cast to `decoder_dtype`.
///
/// For dense projections, runs the matmul in Float32 (matching M=1 GEMV's F32
/// register accumulation instead of M=3072 BF16 GEMM), rounds the matmul output
/// to `dense_matmul_dtype(table.dtype, weight.dtype)` BEFORE adding the original
/// bias (matching `FastLinear::forward`'s `matmul` + `add` semantics), and then
/// casts to `decoder_dtype`.
#[doc(hidden)]
pub fn project_embedding_table(
    table: &MxArray,
    proj: &FastLinear,
    dense_wt_f32: Option<&MxArray>,
    decoder_dtype: DType,
) -> Result<MxArray> {
    let mut out = if !proj.is_quantized() {
        let owned_wt;
        let wt_f32 = match dense_wt_f32 {
            Some(wt) => wt,
            None => {
                owned_wt = dense_projection_wt_f32(proj)?;
                &owned_wt
            }
        };
        let table_dtype = table.dtype()?;
        let matmul_dtype = dense_matmul_dtype(table_dtype, proj.get_weight().dtype()?);
        let mut y = if table_dtype == DType::Float32 {
            table.matmul(wt_f32)?
        } else {
            table.astype(DType::Float32)?.matmul(wt_f32)?
        };
        if y.dtype()? != matmul_dtype {
            y = y.astype(matmul_dtype)?;
        }
        if let Some(bias) = proj.get_bias() {
            y = y.add(&bias)?;
        }
        y
    } else {
        proj.forward(table)?
    };
    if out.dtype()? != decoder_dtype {
        out = out.astype(decoder_dtype)?;
    }
    Ok(out)
}

impl CodePredictor {
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn load_deferred(
        w: &Weights,
        talker_hidden: i64,
        talker_dtype: DType,
        num_code_groups: usize,
        p: &super::config::PredictorConfig,
    ) -> Result<(Self, Vec<MxArray>)> {
        Self::load_deferred_with_backend(w, talker_hidden, talker_dtype, num_code_groups, p, true)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn load_deferred_with_backend(
        w: &Weights,
        talker_hidden: i64,
        talker_dtype: DType,
        num_code_groups: usize,
        p: &super::config::PredictorConfig,
        enable_fused: bool,
    ) -> Result<(Self, Vec<MxArray>)> {
        Self::validate_weights(w, talker_hidden, num_code_groups, p)?;
        Self::build_validated(
            w,
            talker_hidden,
            talker_dtype,
            num_code_groups,
            p,
            enable_fused,
        )
    }

    /// Validate CodePredictor transformer, heads, embeddings, and optional
    /// projection metadata/shapes/quantization without triggering any GPU eval.
    fn validate_weights(
        w: &Weights,
        talker_hidden: i64,
        num_code_groups: usize,
        p: &super::config::PredictorConfig,
    ) -> Result<()> {
        p.transformer.validate()?;
        for i in 0..p.transformer.num_hidden_layers {
            DecoderLayer::validate_weights(
                w,
                &format!("talker.code_predictor.model.layers.{i}"),
                &p.transformer,
                true,
                false,
            )?;
        }
        w.expect_shape(
            "talker.code_predictor.model.norm.weight",
            &[p.transformer.hidden_size],
        )?;
        for i in 0..num_code_groups - 1 {
            w.expect_linear(
                &format!("talker.code_predictor.lm_head.{i}"),
                p.vocab_size as i64,
                p.transformer.hidden_size,
            )?;
        }
        let _ = w.get("talker.model.codec_embedding.weight")?;
        for i in 0..num_code_groups - 1 {
            let _ = w.get(&format!(
                "talker.code_predictor.model.codec_embedding.{i}.weight"
            ))?;
        }
        if talker_hidden != p.transformer.hidden_size {
            w.expect_linear(
                "talker.code_predictor.small_to_mtp_projection",
                p.transformer.hidden_size,
                talker_hidden,
            )?;
        }
        Ok(())
    }

    fn build_validated(
        w: &Weights,
        talker_hidden: i64,
        talker_dtype: DType,
        num_code_groups: usize,
        p: &super::config::PredictorConfig,
        enable_fused: bool,
    ) -> Result<(Self, Vec<MxArray>)> {
        let codec_embedding_w = w.get("talker.model.codec_embedding.weight")?;
        let residual_embedding_ws: Vec<MxArray> = (0..num_code_groups - 1)
            .map(|i| {
                w.get(&format!(
                    "talker.code_predictor.model.codec_embedding.{i}.weight"
                ))
            })
            .collect::<Result<_>>()?;
        let decoder_dtype = w.get("talker.code_predictor.model.norm.weight")?.dtype()?;
        let step0_dtype = dense_matmul_dtype(talker_dtype, codec_embedding_w.dtype()?);
        let proj_prefix = (talker_hidden != p.transformer.hidden_size)
            .then_some("talker.code_predictor.small_to_mtp_projection");
        let projection = proj_prefix
            .map(|prefix| FastLinear::from_linear(w.linear(prefix)?))
            .transpose()?;
        let mut projected_tables: Vec<MxArray> = Vec::new();
        let (projected_codec_w, projected_res_ws) = if let Some(proj) = &projection {
            let dense_wt_f32 = (!proj.is_quantized())
                .then(|| dense_projection_wt_f32(proj))
                .transpose()?;
            // Step 0 originally concatenates `hidden` (`talker_dtype`) and
            // `codec_embedding(tok0)` before `projection`, promoting both rows
            // to `step0_dtype`. Promote `codec_embedding_w` to `step0_dtype`
            // before pre-projecting so both dense and quantized projections
            // observe the exact promoted input dtype.
            let codec_input = if codec_embedding_w.dtype()? == step0_dtype {
                codec_embedding_w.clone()
            } else {
                codec_embedding_w.astype(step0_dtype)?
            };
            let proj_codec_w =
                project_embedding_table(&codec_input, proj, dense_wt_f32.as_ref(), decoder_dtype)?;
            projected_tables.push(proj_codec_w.clone());
            let mut proj_res_ws = Vec::with_capacity(num_code_groups.saturating_sub(2));
            for res_w in residual_embedding_ws
                .iter()
                .take(num_code_groups.saturating_sub(2))
            {
                let proj_res_w =
                    project_embedding_table(res_w, proj, dense_wt_f32.as_ref(), decoder_dtype)?;
                projected_tables.push(proj_res_w.clone());
                proj_res_ws.push(proj_res_w);
            }
            (Some(proj_codec_w), proj_res_ws)
        } else {
            (None, Vec::new())
        };

        let fused_plan = if enable_fused {
            PredictorFusedPlan::create(
                w,
                "talker.code_predictor.model",
                "talker.code_predictor.lm_head",
                proj_prefix,
                num_code_groups,
                p,
                &codec_embedding_w,
                &residual_embedding_ws,
                projected_codec_w.as_ref(),
                &projected_res_ws,
                projected_codec_w.as_ref().map(|_| step0_dtype),
            )?
        } else {
            None
        };
        let codec_embedding = Embedding::from_weight(&codec_embedding_w)?;
        let residual_embeddings = residual_embedding_ws
            .iter()
            .map(Embedding::from_weight)
            .collect::<Result<Vec<_>>>()?;
        let backend = if let Some(plan) = fused_plan {
            // `PredictorFusedPlan` owns the fused decoder, lm_heads, projection,
            // and pre-projected tables; skip eager wrappers so original separate
            // Q/K/V/Gate/Up weights are freed once `Weights` drops.
            PredictorBackend::Fused(plan)
        } else {
            let decoder = Decoder::load_deferred(
                w,
                "talker.code_predictor.model",
                &p.transformer,
                true,
                false,
                true,
            )?;
            let projected_codec_embedding = projected_codec_w
                .as_ref()
                .map(Embedding::from_weight)
                .transpose()?;
            let projected_residual_embeddings = projected_res_ws
                .iter()
                .map(Embedding::from_weight)
                .collect::<Result<Vec<_>>>()?;
            let heads = (0..num_code_groups - 1)
                .map(|i| {
                    FastLinear::from_linear(
                        w.linear(&format!("talker.code_predictor.lm_head.{i}"))?,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            PredictorBackend::Eager(Box::new(EagerCodePredictor {
                decoder,
                projected_codec_embedding,
                projected_residual_embeddings,
                projection,
                heads,
                step0_proj_dtype: projected_codec_w.as_ref().map(|_| step0_dtype),
            }))
        };
        Ok((
            Self {
                backend,
                codec_embedding,
                residual_embeddings,
                num_layers: p.transformer.num_hidden_layers,
                num_code_groups,
                vocab_size: p.vocab_size,
            },
            projected_tables,
        ))
    }

    #[doc(hidden)]
    pub fn has_fused_plan(&self) -> bool {
        matches!(self.backend, PredictorBackend::Fused(_))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn has_eager_fallback(&self) -> bool {
        matches!(self.backend, PredictorBackend::Eager(_))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn eager(&self) -> Option<&EagerCodePredictor> {
        match &self.backend {
            PredictorBackend::Eager(eager) => Some(eager),
            PredictorBackend::Fused(_) => None,
        }
    }

    fn state(&self) -> Vec<AttentionState> {
        (0..self.num_layers)
            .map(|_| AttentionState::default())
            .collect()
    }

    #[doc(hidden)]
    pub fn extra_weight_bytes(&self) -> Result<u64> {
        match &self.backend {
            PredictorBackend::Fused(_) => Ok(0),
            PredictorBackend::Eager(eager) => eager.decoder.extra_weight_bytes(),
        }
    }

    #[doc(hidden)]
    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        match &self.backend {
            PredictorBackend::Fused(_) => {
                // The fused plan owns and evaluates its own stacked/transposed
                // weights; no Rust-side fallback transposes exist.
            }
            PredictorBackend::Eager(eager) => {
                eager.decoder.collect_derived(out);
                if let Some(proj) = &eager.projection {
                    proj.collect_derived(out);
                }
                for head in &eager.heads {
                    head.collect_derived(out);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_eager(
        &self,
        eager: &EagerCodePredictor,
        hidden: &MxArray,
        tok0: &MxArray,
        keys: &MxArray,
        temperature: f64,
        top_k: i32,
        top_p: f64,
        code_state: &mut Option<Vec<AttentionState>>,
    ) -> Result<(MxArray, MxArray)> {
        let valid = self.vocab_size as i64;
        let num_steps = self.num_code_groups - 1;
        let states = match code_state {
            Some(states) => states,
            None => {
                let mut states = eager.decoder.state();
                for state in &mut states {
                    state.kv = KVCache::with_growth_step(self.num_code_groups)?;
                }
                code_state.insert(states)
            }
        };
        for state in states.iter_mut() {
            state.kv.reset_keep_capacity();
            state.position = 0;
        }
        let mut tokens = Vec::with_capacity(self.num_code_groups);
        tokens.push(tok0.clone());
        let mut embed = self.codec_embedding.forward(tok0)?;
        for i in 0..num_steps {
            let x = if i == 0 {
                let step0_dtype = dense_matmul_dtype(hidden.dtype()?, embed.dtype()?);
                match (&eager.projection, &eager.projected_codec_embedding) {
                    (Some(proj), Some(proj_codec))
                        if eager.step0_proj_dtype == Some(step0_dtype) =>
                    {
                        let h_proj = if hidden.dtype()? == step0_dtype {
                            proj.forward(hidden)?
                        } else {
                            proj.forward(&hidden.astype(step0_dtype)?)?
                        };
                        let e0_proj = proj_codec.forward(tok0)?;
                        cat(&[&h_proj, &e0_proj], 1)?
                    }
                    (Some(proj), _) => proj.forward(&cat(&[hidden, &embed], 1)?)?,
                    (None, _) => cat(&[hidden, &embed], 1)?,
                }
            } else {
                let residual = self.residual_embeddings[i - 1].forward(&tokens[i])?;
                embed = embed.add(&residual)?;
                if let Some(proj_res) = eager.projected_residual_embeddings.get(i - 1) {
                    proj_res.forward(&tokens[i])?
                } else if let Some(proj) = &eager.projection {
                    proj.forward(&residual)?
                } else {
                    residual
                }
            };
            let h = last(&eager.decoder.forward(&x, states)?)?;
            let logits = eager.heads[i].forward(&h)?.reshape(&[1, valid])?;
            let key_i = keys.slice_axis(0, i as i64, i as i64 + 1)?.reshape(&[2])?;
            tokens.push(draw_with_key(&logits, &key_i, temperature, top_k, top_p)?);
        }
        let last_residual = self.residual_embeddings[num_steps - 1].forward(&tokens[num_steps])?;
        embed = embed.add(&last_residual)?;
        let all = cat(&tokens.iter().collect::<Vec<_>>(), 1)?.reshape(&[
            1,
            1,
            self.num_code_groups as i64,
        ])?;
        Ok((all, embed))
    }

    #[allow(clippy::too_many_arguments)]
    #[doc(hidden)]
    pub fn predict(
        &self,
        hidden: &MxArray,
        tok0: &MxArray,
        keys: &MxArray,
        temperature: f64,
        top_k: i32,
        top_p: f64,
        code_state: &mut Option<Vec<AttentionState>>,
    ) -> Result<(MxArray, MxArray)> {
        match &self.backend {
            PredictorBackend::Fused(plan) => {
                let states = match code_state {
                    Some(states) if states.len() == plan.num_layers => states,
                    _ => code_state.insert(self.state()),
                };
                plan.step(hidden, tok0, keys, temperature, top_k, top_p, states)
            }
            PredictorBackend::Eager(eager) => self.predict_eager(
                eager,
                hidden,
                tok0,
                keys,
                temperature,
                top_k,
                top_p,
                code_state,
            ),
        }
    }
}

pub struct NativeModel {
    speaker: Option<super::speaker::SpeakerEncoder>,
    encoder: Option<super::encoder::CodecEncoder>,
    voices: VoiceStore<VoiceCondition>,
    pub config: ModelConfig,
    pub codec: CodecDecoder,
    #[doc(hidden)]
    pub tokenizer: TextTokenizer,
    #[doc(hidden)]
    pub talker: Decoder,
    code_predictor: CodePredictor,
    text_embedding: Embedding,
    projection1: Linear,
    projection2: Linear,
    /// Retained only when `talker` falls back to the eager Rust decoder;
    /// `TalkerFusedPlan` owns `codec_head` when active.
    #[doc(hidden)]
    pub head: Option<Linear>,
    defaults: GenerationConfig,
}
pub struct GenerationStats {
    pub synthesis_ms: f64,
    pub first_pcm_ms: Option<f64>,
    pub reason: &'static str,
}

pub fn cat(arrays: &[&MxArray], axis: i32) -> Result<MxArray> {
    MxArray::concatenate_many(arrays.to_vec(), Some(axis))
}
#[doc(hidden)]
pub fn last(x: &MxArray) -> Result<MxArray> {
    let n = x.shape()?[1];
    x.slice_axis(1, n - 1, n)
}

impl NativeModel {
    pub fn load(path: &Path) -> Result<(Self, u64)> {
        let config: ModelConfig = read_json(&path.join("config.json"))?;
        let codec_config: CodecConfig = read_json(&path.join("speech_tokenizer/config.json"))?;
        config.validate(&codec_config)?;
        super::conditioning::Profile::resolve(&config).validate_model()?;
        let needs_reference_audio = config.tts_model_type == "base";
        let w = Weights::load(path)?;
        let audio = Weights::load_with_prefix(
            &path.join("speech_tokenizer"),
            (!needs_reference_audio).then_some("decoder."),
        )?;
        let c = &config.talker_config;
        let p = &c.code_predictor_config;
        for group in 0..c.num_code_groups {
            let semantic = group < codec_config.decoder_config.num_semantic_quantizers;
            let family = if semantic { "rvq_first" } else { "rvq_rest" };
            let index = if semantic {
                group
            } else {
                group - codec_config.decoder_config.num_semantic_quantizers
            };
            let book = audio.get(&format!(
                "decoder.quantizer.{family}.vq.layers.{index}._codebook.embedding_sum"
            ))?;
            if book.shape()?[0] < p.vocab_size as i64 {
                return Err(Error::from_reason(
                    "Codec codebook does not cover the generation vocabulary",
                ));
            }
        }
        w.expect_shape(
            "talker.model.text_embedding.weight",
            &[c.text_vocab_size as i64, c.text_hidden_size],
        )?;
        w.expect_shape(
            "talker.model.codec_embedding.weight",
            &[c.vocab_size as i64, c.transformer.hidden_size],
        )?;
        w.expect_linear(
            "talker.text_projection.linear_fc1",
            c.text_hidden_size,
            c.text_hidden_size,
        )?;
        w.expect_linear(
            "talker.text_projection.linear_fc2",
            c.transformer.hidden_size,
            c.text_hidden_size,
        )?;
        w.expect_linear(
            "talker.codec_head",
            c.vocab_size as i64,
            c.transformer.hidden_size,
        )?;
        for i in 0..c.num_code_groups - 1 {
            w.expect_shape(
                &format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
                &[p.vocab_size as i64, c.transformer.hidden_size],
            )?;
            w.expect_linear(
                &format!("talker.code_predictor.lm_head.{i}"),
                p.vocab_size as i64,
                p.transformer.hidden_size,
            )?;
        }
        Decoder::validate_talker_weights(&w, "talker.model", "talker.codec_head", &c.transformer)?;
        CodePredictor::validate_weights(&w, c.transformer.hidden_size, c.num_code_groups, p)?;
        let speaker = if needs_reference_audio {
            Some(super::speaker::SpeakerEncoder::load_deferred(
                &w,
                config
                    .speaker_encoder_config
                    .clone()
                    .unwrap_or(serde_json::json!({})),
            )?)
        } else {
            None
        };
        let encoder = if needs_reference_audio {
            Some(super::encoder::CodecEncoder::load_deferred(
                &audio,
                &codec_config,
            )?)
        } else {
            None
        };
        let tokenizer = TextTokenizer::load(path)?;
        let text_embedding = Embedding::from_weight(&w.get("talker.model.text_embedding.weight")?)?;
        let projection1 = w.linear("talker.text_projection.linear_fc1")?;
        let projection2 = w.linear("talker.text_projection.linear_fc2")?;
        let codec = CodecDecoder::load_deferred(&audio, codec_config)?;
        let defaults: GenerationConfig = read_json(&path.join("generation_config.json"))?;

        // All metadata, shape, dtype, quantization, and sidecar validations
        // have passed and no checkpoint tensor has been evaluated yet; warm
        // the OS page cache for `w` right before fused-plan creation runs its
        // first GPU evals.
        w.prewarm();
        let talker = Decoder::build_talker_validated(
            &w,
            "talker.model",
            "talker.codec_head",
            &c.transformer,
        )?;
        let (code_predictor, projected_tables) = CodePredictor::build_validated(
            &w,
            c.transformer.hidden_size,
            talker.dtype,
            c.num_code_groups,
            p,
            true,
        )?;
        let skip_fused_talker = talker.has_fused_plan();
        let skip_fused_predictor = code_predictor.has_fused_plan();
        let head = (!skip_fused_talker)
            .then(|| w.linear("talker.codec_head"))
            .transpose()?;

        let model = Self {
            speaker,
            encoder,
            voices: VoiceStore::new(VOICE_LIMITS),
            tokenizer,
            talker,
            code_predictor,
            text_embedding,
            projection1,
            projection2,
            head,
            codec,
            defaults,
            config,
        };
        let mut to_eval: Vec<&MxArray> = Vec::new();
        for (name, arr) in &w.tensors {
            // Fused plans already evaluated their stacked/transposed buffers;
            // skip original separate weights that `w` is about to drop.
            if skip_fused_talker
                && (name.starts_with("talker.model.layers.")
                    || name.starts_with("talker.model.norm.")
                    || name.starts_with("talker.codec_head."))
            {
                continue;
            }
            if skip_fused_predictor && name.starts_with("talker.code_predictor.") {
                continue;
            }
            to_eval.push(arr);
        }
        to_eval.extend(audio.tensors.values());
        model.collect_derived(&mut to_eval);
        to_eval.extend(projected_tables.iter());
        // Warm speech-tokenizer checkpoint pages right before GPU eval so
        // earlier validation or Talker/CodePredictor failures never read them.
        audio.prewarm();
        eval_chunks(&to_eval)?;
        let extra_bytes = arrays_nbytes(&projected_tables)?
            + model.talker.extra_weight_bytes()?
            + model.code_predictor.extra_weight_bytes()?;
        Ok((model, w.bytes()? + audio.bytes()? + extra_bytes))
    }

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.talker.collect_derived(out);
        self.code_predictor.collect_derived(out);
        self.codec.collect_derived(out);
        if let Some(encoder) = &self.encoder {
            encoder.collect_derived(out);
        }
        if let Some(speaker) = &self.speaker {
            speaker.collect_derived(out);
        }
    }
    pub fn metadata(&self) -> String {
        let t = &self.config.talker_config;
        serde_json::json!({"family":"qwen3_tts", "variant":self.config.tts_model_type,
            "sampleRate":self.codec.config.output_sample_rate,"channels":1,
            "samplesPerFrame":self.codec.config.decode_upsample_rate,
            "voices":t.spk_id.keys().collect::<Vec<_>>(), "languages":t.codec_language_id.keys().collect::<Vec<_>>(),
            "conditioning": super::conditioning::Profile::resolve(&self.config).metadata(),
            "voiceCloning":self.speaker.is_some(), "textStreaming":"segmented", "audioStreaming":true}).to_string()
    }
    #[doc(hidden)]
    pub fn text_embed(&self, ids: &[i32]) -> Result<MxArray> {
        if ids.len()
            > self
                .config
                .talker_config
                .transformer
                .max_position_embeddings
        {
            return Err(Error::from_reason(
                "TTS text exceeds model context capacity",
            ));
        }
        let ids = MxArray::from_int32(ids, &[1, ids.len() as i64])?;
        self.projection2.forward(&Activations::silu(
            &self
                .projection1
                .forward(&self.text_embedding.forward(&ids)?)?,
        )?)
    }
    fn codec_embed(&self, ids: &[i32]) -> Result<MxArray> {
        self.code_predictor
            .codec_embedding
            .forward(&MxArray::from_int32(ids, &[1, ids.len() as i64])?)
    }
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn prepare(&self, text: &str, options: &Options) -> Result<(MxArray, MxArray, MxArray)> {
        super::conditioning::Profile::resolve(&self.config).validate(options)?;
        let (body, trailing, pad) = self.prepare_body(text, options)?;
        let ids = self.instruction_tokens(options)?;
        if !ids.is_empty() {
            Ok((cat(&[&self.text_embed(&ids)?, &body], 1)?, trailing, pad))
        } else {
            Ok((body, trailing, pad))
        }
    }
    #[doc(hidden)]
    pub fn instruction_tokens(&self, options: &Options) -> Result<Vec<i32>> {
        super::conditioning::Profile::resolve(&self.config).validate(options)?;
        match super::conditioning::instruction(options) {
            Some(instruct) => self.tokenizer.encode_instruction(&instruct),
            None => Ok(vec![]),
        }
    }
    #[doc(hidden)]
    pub fn prepare_body(
        &self,
        text: &str,
        options: &Options,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        if options.prepared_voice_id.is_some() {
            return self.prepare_icl(text, options);
        }
        let c = &self.config.talker_config;
        let voice = options.voice.as_deref().map(str::to_lowercase);
        let speaker = voice
            .as_ref()
            .map(|voice| {
                c.spk_id
                    .get(voice)
                    .ok_or_else(|| Error::from_reason(format!("Unknown voice {voice}")))
            })
            .transpose()?;
        let lang = options.language.as_deref().unwrap_or("auto").to_lowercase();
        let lang = if lang == "auto" || lang == "chinese" {
            c.spk_is_dialect
                .get(voice.as_deref().unwrap_or(""))
                .and_then(|v| v.as_str())
                .map(str::to_owned)
                .unwrap_or(lang)
        } else {
            lang
        };
        let prefix = if lang == "auto" {
            vec![
                c.codec_nothink_id,
                c.codec_think_bos_id,
                c.codec_think_eos_id,
            ]
        } else {
            let id = c
                .codec_language_id
                .get(&lang)
                .ok_or_else(|| Error::from_reason(format!("Unsupported language {lang}")))?;
            vec![
                c.codec_think_id,
                c.codec_think_bos_id,
                *id,
                c.codec_think_eos_id,
            ]
        };
        let language_prefix = self.codec_embed(&prefix)?;
        let suffix = self.codec_embed(&[c.codec_pad_id, c.codec_bos_id])?;
        let speaker = speaker.map(|id| self.codec_embed(&[*id])).transpose()?;
        let mut parts = vec![&language_prefix];
        if let Some(speaker) = &speaker {
            parts.push(speaker);
        }
        parts.push(&suffix);
        let prefix = cat(&parts, 1)?;
        let pad = self.text_embed(&[self.config.tts_pad_token_id])?;
        let bos = self.text_embed(&[self.config.tts_bos_token_id])?;
        let eos = self.text_embed(&[self.config.tts_eos_token_id])?;
        let role = self.text_embed(&self.tokenizer.encode("<|im_start|>assistant\n")?)?;
        let body = self.tokenizer.encode_text(text)?;
        if body.is_empty() {
            return Err(Error::from_reason("Cannot synthesize empty text"));
        }
        let embeds = self.text_embed(&body)?;
        let n = prefix.shape()?[1];
        let leading = cat(
            &[
                &pad.broadcast_to(&[1, n - 2, c.transformer.hidden_size])?,
                &bos,
            ],
            1,
        )?
        .add(&prefix.slice_axis(1, 0, n - 1)?)?;
        let first = embeds
            .slice_axis(1, 0, 1)?
            .add(&prefix.slice_axis(1, n - 1, n)?)?;
        let trailing = cat(&[&embeds.slice_axis(1, 1, body.len() as i64)?, &eos], 1)?;
        Ok((cat(&[&role, &leading, &first], 1)?, trailing, pad))
    }
    pub fn prepare_voice(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        transcript: String,
        cancelled: &AtomicBool,
    ) -> Result<String> {
        super::check_cancelled(cancelled)?;
        if sample_rate == 0
            || audio.is_empty()
            || audio.iter().any(|x| !x.is_finite())
            || transcript.trim().is_empty()
        {
            return Err(Error::new(
                napi::Status::InvalidArg,
                "Reference audio, sample rate and transcript must be valid and nonempty",
            ));
        }
        let speaker = self
            .speaker
            .as_ref()
            .ok_or_else(|| Error::from_reason("This TTS model does not support voice cloning"))?;
        let encoder = self
            .encoder
            .as_ref()
            .ok_or_else(|| Error::from_reason("Speech tokenizer encoder unavailable"))?;
        encoder.validate_audio_length(
            audio.len(),
            sample_rate,
            self.codec.config.input_sample_rate,
        )?;
        let key = voice_key(&audio, sample_rate, &transcript);
        if let Some(id) = self.voices.reuse(key) {
            return Ok(id);
        }
        let speaker_audio =
            mlx_audio::dsp::resample_mono_cow(&audio, sample_rate, speaker.config.sample_rate);
        super::check_cancelled(cancelled)?;
        let codec_audio = if self.codec.config.input_sample_rate == speaker.config.sample_rate {
            Cow::Borrowed(speaker_audio.as_ref())
        } else {
            mlx_audio::dsp::resample_mono_cow(
                &audio,
                sample_rate,
                self.codec.config.input_sample_rate,
            )
        };
        super::check_cancelled(cancelled)?;
        struct Tf32Guard;
        impl Drop for Tf32Guard {
            fn drop(&mut self) {
                crate::array::set_thread_tf32(None);
            }
        }
        let speaker = {
            // Keep F32 `speaker_mel` filterbank GEMM in exact IEEE F32 on NAX
            // GPUs without affecting BF16 ECAPA-TDNN or downstream F32 codec ops.
            crate::array::set_thread_tf32(Some(false));
            let _tf32_guard = Tf32Guard;
            let speaker = speaker.encode(&speaker_audio)?;
            MxArray::eval_arrays(&[&speaker])?;
            speaker
        };
        super::check_cancelled(cancelled)?;
        let codes = encoder.encode(&codec_audio)?;
        MxArray::eval_arrays(&[&codes])?;
        super::check_cancelled(cancelled)?;
        let condition = VoiceCondition {
            speaker,
            codec_prefix: self.codec.prepare_prefix(&codes, cancelled)?,
            codes,
            text: self.tokenizer.encode_text(&transcript)?,
        };
        super::check_cancelled(cancelled)?;
        let bytes = condition.nbytes();
        Ok(self.voices.insert(key, condition, bytes))
    }
    pub fn voice_ids(&self) -> impl Iterator<Item = String> + '_ {
        self.voices.ids()
    }
    pub fn release_voice(&mut self, id: &str) {
        self.voices.release(id);
    }
    fn condition(&self, options: &Options) -> Result<&VoiceCondition> {
        let id = options
            .prepared_voice_id
            .as_ref()
            .ok_or_else(|| Error::from_reason("Base TTS requires a prepared reference voice"))?;
        self.voices
            .get(id)
            .ok_or_else(|| Error::from_reason("Prepared voice does not belong to this model"))
    }
    fn prepare_icl(&self, text: &str, options: &Options) -> Result<(MxArray, MxArray, MxArray)> {
        let condition = self.condition(options)?;
        let c = &self.config.talker_config;
        let target = self.tokenizer.encode_text(text)?;
        if target.is_empty() {
            return Err(Error::from_reason("Cannot synthesize empty text"));
        }
        let text_ids = [condition.text.as_slice(), &target].concat();
        let pad = self.text_embed(&[self.config.tts_pad_token_id])?;
        let bos = self.text_embed(&[self.config.tts_bos_token_id])?;
        let eos = self.text_embed(&[self.config.tts_eos_token_id])?;
        let text = cat(&[&self.text_embed(&text_ids)?, &eos], 1)?
            .add(&self.codec_embed(&[c.codec_pad_id])?)?;
        let ref_frames = condition.codes.shape()?[1];
        let mut codec = self.code_predictor.codec_embedding.forward(
            &condition
                .codes
                .slice_axis(2, 0, 1)?
                .reshape(&[1, ref_frames])?,
        )?;
        for (i, embedding) in self.code_predictor.residual_embeddings.iter().enumerate() {
            let ids = condition
                .codes
                .slice_axis(2, i as i64 + 1, i as i64 + 2)?
                .reshape(&[1, ref_frames])?;
            codec = codec.add(&embedding.forward(&ids)?)?;
        }
        let codec = cat(&[&self.codec_embed(&[c.codec_bos_id])?, &codec], 1)?.add(&pad)?;
        let lang = options.language.as_deref().unwrap_or("auto").to_lowercase();
        let prefix = if lang == "auto" {
            vec![
                c.codec_nothink_id,
                c.codec_think_bos_id,
                c.codec_think_eos_id,
            ]
        } else {
            vec![
                c.codec_think_id,
                c.codec_think_bos_id,
                *c.codec_language_id
                    .get(&lang)
                    .ok_or_else(|| Error::from_reason(format!("Unsupported language {lang}")))?,
                c.codec_think_eos_id,
            ]
        };
        let prefix = cat(
            &[
                &self.codec_embed(&prefix)?,
                &condition.speaker.astype(self.talker.dtype)?,
                &self.codec_embed(&[c.codec_pad_id, c.codec_bos_id])?,
            ],
            1,
        )?;
        let n = prefix.shape()?[1];
        let leading = cat(
            &[
                &pad.broadcast_to(&[1, n - 2, c.transformer.hidden_size])?,
                &bos,
            ],
            1,
        )?
        .add(&prefix.slice_axis(1, 0, n - 1)?)?;
        let role = self.text_embed(&self.tokenizer.encode("<|im_start|>assistant\n")?)?;
        Ok((cat(&[&role, &leading, &text, &codec], 1)?, pad.clone(), pad))
    }
    pub fn generate(
        &self,
        text: &str,
        options: Options,
        cancelled: &AtomicBool,
        prefix_cache: &mut super::prefix::PrefixCache,
        mut emit: impl FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<GenerationStats> {
        let started = Instant::now();
        let instruction_ids = self.instruction_tokens(&options)?;
        let (mut input, trailing, pad) = self.prepare_body(text, &options)?;
        let mut talker_state = self.talker.state();
        // The decode reserve below is capped at RESERVE_HORIZON_FRAMES, so any
        // growth past it amortizes in slabs of the same granularity on both
        // fused and eager Talker paths.
        for state in &mut talker_state {
            state.kv = KVCache::with_growth_step(RESERVE_HORIZON_FRAMES)?;
        }
        let mut code_state: Option<Vec<AttentionState>> = None;
        let mut codec_state = if options.prepared_voice_id.is_some() {
            self.condition(&options)?.codec_prefix.fork()?
        } else {
            self.codec.state()
        };
        let c = &self.config.talker_config;
        let temperature = sampling_temperature(
            options.temperature,
            self.defaults.temperature,
            self.defaults.do_sample,
        );
        let top_k = options.top_k.unwrap_or(self.defaults.top_k);
        let top_p = options.top_p.unwrap_or(self.defaults.top_p);
        let penalty = options
            .repetition_penalty
            .unwrap_or(self.defaults.repetition_penalty);
        if !temperature.is_finite()
            || temperature < 0.
            || top_k < 0
            || !top_p.is_finite()
            || !(0.0..=1.0).contains(&top_p)
            || penalty <= 0.
            || !penalty.is_finite()
        {
            return Err(Error::from_reason("Invalid TTS sampling options"));
        }
        // ICL needs a stronger penalty: the reference floors it at 1.5 to
        // prevent code degeneration with long reference audio prefills.
        let penalty = if options.prepared_voice_id.is_some() {
            penalty.max(1.5)
        } else {
            penalty
        };
        let max_frames = options.max_frames.unwrap_or(self.defaults.max_new_tokens);
        let chunk_frames = options.chunk_frames.unwrap_or(2).min(max_frames);
        if max_frames == 0 || chunk_frames == 0 || chunk_frames > max_frames {
            return Err(Error::from_reason("Invalid TTS frame limits"));
        }
        if max_frames > c.transformer.max_position_embeddings
            || instruction_ids
                .len()
                .checked_add(input.shape()?[1] as usize)
                .is_none_or(|n| n > c.transformer.max_position_embeddings - max_frames)
        {
            return Err(Error::from_reason("TTS request exceeds context capacity"));
        }
        if cancelled.load(Ordering::Acquire) {
            return Err(Error::from_reason("TTS cancelled"));
        }
        if !instruction_ids.is_empty() {
            if prefix_cache.enabled() {
                talker_state = prefix_cache.prepare(
                    &instruction_ids,
                    &self.talker,
                    || self.text_embed(&instruction_ids),
                    cancelled,
                )?;
            } else {
                input = cat(&[&self.text_embed(&instruction_ids)?, &input], 1)?;
            }
        }
        if let Some(first) = talker_state.first() {
            let bound = i64::from(first.kv.get_offset())
                .saturating_add(input.shape()?[1])
                .saturating_add(max_frames.min(RESERVE_HORIZON_FRAMES) as i64);
            for state in &mut talker_state {
                state.kv.reserve(bound)?;
            }
        }
        let mut rng =
            StdRng::seed_from_u64(options.seed.map(u64::from).unwrap_or_else(rand::random));
        let valid = c.code_predictor_config.vocab_size;
        let num_predictor_steps = c.num_code_groups - 1;
        // The reference penalizes only the last 64 group-0 tokens; empty slots
        // hold `vocab_size` (out of range), which `sample_talker_logits` skips.
        const REPETITION_CONTEXT_SIZE: usize = 64;
        let mut history = MxArray::from_int32(
            &vec![c.vocab_size as i32; REPETITION_CONTEXT_SIZE],
            &[1, REPETITION_CONTEXT_SIZE as i64],
        )?;
        let mut pending = Vec::new();
        // Chunk PCM is submitted without waiting and read back one frame
        // later, so its GPU work overlaps that frame's host-side graph build.
        let mut deferred_pcm: Option<MxArray> = None;
        let mut first_pcm_ms = None;
        let mut blocked = 0.;
        let mut reason = "length";
        let bootstrap_frame =
            bootstrap_silence_eligible(&options).then_some(self.codec.config.decode_upsample_rate);
        // A droppable frame 0 is decoded together with frame 1, so frame 1
        // still leaves in the first chunk.
        let lead = if bootstrap_frame.is_some() { 2 } else { 1 };
        // Decode-phase allocator ceiling: scoped to the frame loop only
        // (dflash2_decode.rs:1113 discipline) so prompt prefills above stay
        // under the load-time safety cap; a decode step only needs room to
        // recycle its own transients, so the pool is capped for exactly this
        // scope and lifted on drop. The cadence is once per text segment —
        // synthesize issues one generate per segment — and while live the
        // cap composes by minimum with other models' ceilings in the shared
        // process pool (cache_limit.rs coordinator semantics).
        // No periodic clear_cache: between-turn draining is the server's
        // idle sweeper (cache_limit.rs documents why per-request drains are
        // wrong on a multi-model process).
        let _decode_cap = crate::cache_limit::coordinator().push_decode_limit(
            crate::cache_limit::decode_cache_limit(tts_step_transient(
                &self.config,
                &self.codec.config,
                chunk_frames.max(lead),
            )),
        );
        // On backends with async overlap (Metal), frame t+1's graph is built
        // and submitted before frame t's group-0 token is read, so the
        // host-side build overlaps the GPU. On synchronous backends (CUDA),
        // evaluate and retire each frame immediately so EOS does not run a
        // wasted speculative frame and chunks emit without 1-frame lag.
        let use_overlap = crate::accelerator::supports_async_overlap();
        let mut in_flight: Option<(MxArray, MxArray)> = None;
        let mut width = lead;
        let mut retire = |all: MxArray, token: MxArray, emit_now: bool| -> Result<bool> {
            // item_at waits for this frame's eval only; the successor is
            // already queued behind it, so its PCM readback below is cheap.
            let first = token.item_at_int32(0)?;
            if let Some(pcm) = deferred_pcm.take() {
                emit_pcm(
                    pcm.to_float32_vec()?,
                    bootstrap_frame,
                    &started,
                    &mut first_pcm_ms,
                    &mut blocked,
                    &mut emit,
                )?;
            }
            if first == c.codec_eos_token_id {
                return Ok(false);
            }
            if first < 0 || first as usize >= valid {
                return Err(Error::from_reason("Invalid generated codec ID"));
            }
            pending.push(all);
            if pending.len() >= width {
                let pcm = self.codec.step(
                    &cat(&pending.iter().collect::<Vec<_>>(), 1)?,
                    &mut codec_state,
                )?;
                pending.clear();
                width = chunk_frames;
                if emit_now {
                    emit_pcm(
                        pcm.to_float32_vec()?,
                        bootstrap_frame,
                        &started,
                        &mut first_pcm_ms,
                        &mut blocked,
                        &mut emit,
                    )?;
                } else {
                    MxArray::async_eval_arrays(&[&pcm]);
                    deferred_pcm = Some(pcm);
                }
            }
            Ok(true)
        };
        let mut predictor_seeds = vec![0u64; num_predictor_steps];
        for step in 0..max_frames {
            if cancelled.load(Ordering::Acquire) {
                reason = "cancelled";
                break;
            }
            // The first chunk is retired before the next frame is built so
            // its PCM is not queued behind another frame: one frame of lost
            // overlap per segment buys the lowest first-PCM latency.
            if use_overlap
                && step == lead
                && let Some((prev_all, prev_token)) = in_flight.take()
                && !retire(prev_all, prev_token, true)?
            {
                reason = "eos";
                break;
            }
            let (hidden, logits) = self.talker.forward_step_with_logits(
                &input,
                &mut talker_state,
                self.head.as_ref(),
                true,
            )?;
            let logits = logits.reshape(&[1, c.vocab_size as i64])?;
            let talker_seed = if temperature <= 1e-6 {
                0
            } else {
                rng.random::<u64>()
            };
            let talker_key = explicit_key_array(talker_seed)?;
            let token0 = sample_talker_logits(
                &logits,
                &talker_key,
                if penalty != 1.0 { Some(&history) } else { None },
                c.codec_eos_token_id,
                valid as i32,
                temperature,
                top_k,
                top_p,
                penalty,
            )?;
            if temperature <= 1e-6 {
                predictor_seeds.fill(0);
            } else {
                for seed in &mut predictor_seeds {
                    *seed = rng.random::<u64>();
                }
            }
            let keys = explicit_keys_batch(&predictor_seeds)?;
            let (all, embed) = self.code_predictor.predict(
                &hidden,
                &token0,
                &keys,
                temperature,
                top_k,
                top_p,
                &mut code_state,
            )?;
            let t = if (step as i64) < trailing.shape()?[1] {
                trailing.slice_axis(1, step as i64, step as i64 + 1)?
            } else {
                pad.clone()
            };
            input = embed.add(&t)?;
            if penalty != 1. {
                history = cat(
                    &[
                        &history.slice_axis(1, 1, REPETITION_CONTEXT_SIZE as i64)?,
                        &token0.reshape(&[1, 1])?,
                    ],
                    1,
                )?;
                if use_overlap {
                    MxArray::async_eval_arrays(&[&all, &input, &history]);
                } else {
                    MxArray::eval_arrays(&[&all, &token0, &input, &history])?;
                }
            } else if use_overlap {
                MxArray::async_eval_arrays(&[&all, &input]);
            } else {
                MxArray::eval_arrays(&[&all, &token0, &input])?;
            }
            if use_overlap {
                if let Some((prev_all, prev_token)) = in_flight.take()
                    && !retire(prev_all, prev_token, false)?
                {
                    reason = "eos";
                    break;
                }
                in_flight = Some((all, token0));
            } else if !retire(all, token0, true)? {
                reason = "eos";
                break;
            }
        }
        if !cancelled.load(Ordering::Acquire) {
            if let Some((all, token)) = in_flight.take()
                && !retire(all, token, false)?
            {
                reason = "eos";
            }
            // The deferred chunk (produced first) drains before the tail.
            if let Some(pcm) = deferred_pcm.take() {
                emit_pcm(
                    pcm.to_float32_vec()?,
                    bootstrap_frame,
                    &started,
                    &mut first_pcm_ms,
                    &mut blocked,
                    &mut emit,
                )?;
            }
            if !pending.is_empty() {
                emit_pcm(
                    self.codec
                        .step(
                            &cat(&pending.iter().collect::<Vec<_>>(), 1)?,
                            &mut codec_state,
                        )?
                        .to_float32_vec()?,
                    bootstrap_frame,
                    &started,
                    &mut first_pcm_ms,
                    &mut blocked,
                    &mut emit,
                )?;
            }
        }
        Ok(GenerationStats {
            synthesis_ms: started.elapsed().as_secs_f64() * 1000. - blocked,
            first_pcm_ms,
            reason,
        })
    }
}

/// Emit one PCM chunk in frame order, stamp first-PCM latency on the first
/// chunk, and charge only the consumer-send wait to `blocked` so backpressure
/// stays excluded from `synthesis_ms`. The deferred chunk's fp32 readback
/// happens here; `codec.step` already produces float32 output.
///
/// Every chunk goes through here, so the first chunk is checked on every path
/// that completes it. With `bootstrap_frame` (samples per codec frame), a
/// silent frame 0 is dropped from a first chunk longer than one frame; frame 0
/// stays in the codec state.
#[doc(hidden)]
pub fn emit_pcm(
    mut audio: Vec<f32>,
    bootstrap_frame: Option<usize>,
    started: &Instant,
    first_pcm_ms: &mut Option<f64>,
    blocked: &mut f64,
    emit: &mut impl FnMut(Vec<f32>) -> Result<()>,
) -> Result<()> {
    if first_pcm_ms.is_none() {
        if let Some(frame) = bootstrap_frame
            && audio.len() > frame
            && silent_frame(&audio[..frame])
        {
            audio.drain(..frame);
        }
        *first_pcm_ms = Some(started.elapsed().as_secs_f64() * 1000.);
    }
    let wait = Instant::now();
    emit(audio)?;
    *blocked += wait.elapsed().as_secs_f64() * 1000.;
    Ok(())
}

/// Only voice/language pairs measured to open with a silent bootstrap frame
/// under checkpoint sampling; widening needs the same corpus measurement.
#[doc(hidden)]
pub fn bootstrap_silence_eligible(options: &Options) -> bool {
    options.suppress_bootstrap_silence
        && options.prepared_voice_id.is_none()
        && super::conditioning::instruction(options).is_none()
        && options
            .voice
            .as_deref()
            .is_some_and(|voice| voice.eq_ignore_ascii_case("ryan"))
        && options
            .language
            .as_deref()
            .is_some_and(|language| language.eq_ignore_ascii_case("english"))
        && options.temperature.is_none()
        && options.top_k.is_none()
        && options.top_p.is_none()
        && options.repetition_penalty.is_none()
}

/// A NaN sample makes the RMS NaN, so the frame is not silent and is kept.
#[doc(hidden)]
pub fn silent_frame(frame: &[f32]) -> bool {
    const MAX_RMS: f64 = 0.001;
    const MAX_PEAK: f64 = 0.0032;
    let (squares, peak) = frame.iter().fold((0., 0f64), |(squares, peak), &x| {
        let x = f64::from(x);
        (squares + x * x, peak.max(x.abs()))
    });
    (squares / frame.len() as f64).sqrt() <= MAX_RMS && peak <= MAX_PEAK
}

fn draw_with_key(
    logits: &MxArray,
    key: &MxArray,
    temperature: f64,
    top_k: i32,
    top_p: f64,
) -> Result<MxArray> {
    if temperature <= 1e-6 {
        return logits.argmax(-1, Some(true))?.astype(DType::Int32);
    }
    sample_logits_with_key(logits, key, temperature, top_k, top_p)
}

/// First-order estimate of the short-lived bytes one decode step allocates
/// and frees, used to size the turn's decode-time allocator ceiling. Weights
/// and KV caches are resident and excluded; same-size layer intermediates are
/// reused layer to layer, so only one scratch set is counted per forward.
///
/// ```text
/// talker    = vocab × 4 B × 2 (f32 logits + penalized copy)
///             + 3 × (hidden + intermediate) × 2 B   one layer's scratch
/// predictor = (num_code_groups - 1) single-token forwards
///             × 3 × (hidden + intermediate) × 2 B
/// codec     = chunk_frames rows (codes are RVQ-summed before the transformer)
///             × 3 × (hidden + intermediate) × 4 B   f32 decoder scratch
/// conv      = chunk_frames × upsample × decoder_dim × 4 B
///             (widest f32 conv-stack feature map, not summed per stage)
/// pcm       = 2 × chunk_frames × upsample × 4 B     clip + f32 copy
/// ```
#[doc(hidden)]
pub fn tts_step_transient(model: &ModelConfig, codec: &CodecConfig, chunk_frames: usize) -> u64 {
    let dim = |v: i64| v.max(0) as u64;
    let scratch = |c: &TransformerConfig, bytes: u64| {
        dim(c.hidden_size)
            .saturating_add(dim(c.intermediate_size))
            .saturating_mul(3)
            .saturating_mul(bytes)
    };
    let t = &model.talker_config;
    let p = &t.code_predictor_config;
    let logits = dim(t.vocab_size as i64).saturating_mul(4).saturating_mul(2);
    let predictor =
        (t.num_code_groups.saturating_sub(1) as u64).saturating_mul(scratch(&p.transformer, 2));
    let frames = (chunk_frames as u64).max(1);
    let codec_step = frames.saturating_mul(scratch(&codec.decoder_config.transformer, 4));
    let conv_stack = frames
        .saturating_mul(codec.decode_upsample_rate as u64)
        .saturating_mul(dim(codec.decoder_config.decoder_dim))
        .saturating_mul(4);
    let pcm = 2u64
        .saturating_mul(frames)
        .saturating_mul(codec.decode_upsample_rate as u64)
        .saturating_mul(4);
    logits
        .saturating_add(scratch(&t.transformer, 2))
        .saturating_add(predictor)
        .saturating_add(codec_step)
        .saturating_add(conv_stack)
        .saturating_add(pcm)
}
