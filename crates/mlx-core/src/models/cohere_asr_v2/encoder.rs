use std::collections::HashMap;
use std::ffi::CString;

use mlx_sys as sys;
use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};

use super::config::CohereAsrV2Config;
use super::weights::LoadedCohereWeights;

/// Lazy outputs of one single-FFI FastConformer encoder + bridge + cross-KV pass.
pub struct CohereEncoderOutput {
    /// Precomputed, QK-normed cross-attention keys per decoder layer: `[1, H_dec, T_enc, D_dec]`.
    pub cross_k: Vec<MxArray>,
    /// Precomputed cross-attention values per decoder layer: `[1, H_dec, T_enc, D_dec]`.
    pub cross_v: Vec<MxArray>,
    /// Pre-`out_norm` hidden state at `word_timestamp_layer` (when requested): `[1, T_enc, d_enc]`.
    pub tap_timestamp: Option<MxArray>,
    /// Pre-`out_norm` hidden state at `word_boundary_layer` (when requested): `[1, T_enc, d_enc]`.
    pub tap_boundary: Option<MxArray>,
}

/// Hardware-optimized single-FFI C++ FastConformer encoder + bridge + cross-KV plan.
pub struct FusedCohereEncoder {
    plan: *mut sys::mlx_cohere_asr_encoder_plan,
    model_dtype: DType,
    num_dec_layers: usize,
}

// SAFETY: `FusedCohereEncoder` lives exclusively on the dedicated `ModelThread`
// (same thread-confinement invariant as `Qwen3AsrInner`).
unsafe impl Send for FusedCohereEncoder {}

impl Drop for FusedCohereEncoder {
    fn drop(&mut self) {
        if !self.plan.is_null() {
            unsafe { sys::mlx_cohere_asr_encoder_plan_destroy(self.plan) };
            self.plan = std::ptr::null_mut();
        }
    }
}

fn req_ptr(params: &HashMap<String, MxArray>, key: &str) -> Result<*mut sys::mlx_array> {
    params
        .get(key)
        .map(|a| a.handle.0)
        .ok_or_else(|| Error::from_reason(format!("Cohere-ASR v2 encoder missing tensor '{key}'")))
}

fn opt_ptr(params: &HashMap<String, MxArray>, key: &str) -> *mut sys::mlx_array {
    params
        .get(key)
        .map(|a| a.handle.0)
        .unwrap_or(std::ptr::null_mut())
}

impl FusedCohereEncoder {
    pub fn from_loaded(config: &CohereAsrV2Config, loaded: &LoadedCohereWeights) -> Result<Self> {
        let enc = &config.encoder_config;
        let dec = &config.decoder_config;
        let params = &loaded.params;

        let subsampler_keys = [
            "model.encoder.subsampler.layers.0.weight",
            "model.encoder.subsampler.layers.0.bias",
            "model.encoder.subsampler.layers.2.weight",
            "model.encoder.subsampler.layers.2.bias",
            "model.encoder.subsampler.layers.3.weight",
            "model.encoder.subsampler.layers.3.bias",
            "model.encoder.subsampler.layers.5.weight",
            "model.encoder.subsampler.layers.5.bias",
            "model.encoder.subsampler.layers.6.weight",
            "model.encoder.subsampler.layers.6.bias",
            "model.encoder.subsampler.linear.weight",
            "model.encoder.subsampler.linear.bias",
        ];
        let mut subsampler_ptrs = Vec::with_capacity(12);
        for key in subsampler_keys {
            subsampler_ptrs.push(req_ptr(params, key)?);
        }
        let sub_lin_scales = opt_ptr(params, "model.encoder.subsampler.linear.scales");
        let sub_lin_biases = opt_ptr(params, "model.encoder.subsampler.linear.biases");

        let num_layers = enc.num_hidden_layers;
        if loaded.folded_dw_conv.len() != num_layers {
            return Err(Error::from_reason(format!(
                "Cohere-ASR v2 encoder expected {} folded depthwise conv layers, got {}",
                num_layers,
                loaded.folded_dw_conv.len()
            )));
        }
        let mut layer_weights = Vec::with_capacity(num_layers * 29);
        let mut layer_q_scales = Vec::with_capacity(num_layers * 12);
        let mut layer_q_biases = Vec::with_capacity(num_layers * 12);

        for (i, (dw_w, dw_b)) in loaded.folded_dw_conv.iter().enumerate() {
            let p = format!("model.encoder.layers.{i}");
            // 0..5: norms
            layer_weights.push(req_ptr(params, &format!("{p}.norm_feed_forward1.weight"))?);
            layer_weights.push(req_ptr(params, &format!("{p}.norm_self_att.weight"))?);
            layer_weights.push(req_ptr(params, &format!("{p}.norm_conv.weight"))?);
            layer_weights.push(req_ptr(params, &format!("{p}.norm_feed_forward2.weight"))?);
            layer_weights.push(req_ptr(params, &format!("{p}.self_attn.q_norm.weight"))?);
            layer_weights.push(req_ptr(params, &format!("{p}.self_attn.k_norm.weight"))?);

            // 6..17: 12 linear weights (+ matching quant scales/biases)
            let lin_prefixes = [
                format!("{p}.feed_forward1.gate_proj"),
                format!("{p}.feed_forward1.up_proj"),
                format!("{p}.feed_forward1.down_proj"),
                format!("{p}.self_attn.q_proj"),
                format!("{p}.self_attn.k_proj"),
                format!("{p}.self_attn.v_proj"),
                format!("{p}.self_attn.o_proj"),
                format!("{p}.conv.pointwise_conv1"),
                format!("{p}.conv.pointwise_conv2"),
                format!("{p}.feed_forward2.gate_proj"),
                format!("{p}.feed_forward2.up_proj"),
                format!("{p}.feed_forward2.down_proj"),
            ];
            for lp in &lin_prefixes {
                layer_weights.push(req_ptr(params, &format!("{lp}.weight"))?);
                layer_q_scales.push(opt_ptr(params, &format!("{lp}.scales")));
                layer_q_biases.push(opt_ptr(params, &format!("{lp}.biases")));
            }

            // 18..26: 9 optional linear biases
            layer_weights.push(opt_ptr(
                params,
                &format!("{p}.feed_forward1.gate_proj.bias"),
            ));
            layer_weights.push(opt_ptr(params, &format!("{p}.feed_forward1.up_proj.bias")));
            layer_weights.push(opt_ptr(
                params,
                &format!("{p}.feed_forward1.down_proj.bias"),
            ));
            layer_weights.push(opt_ptr(params, &format!("{p}.self_attn.o_proj.bias")));
            layer_weights.push(opt_ptr(params, &format!("{p}.conv.pointwise_conv1.bias")));
            layer_weights.push(opt_ptr(params, &format!("{p}.conv.pointwise_conv2.bias")));
            layer_weights.push(opt_ptr(
                params,
                &format!("{p}.feed_forward2.gate_proj.bias"),
            ));
            layer_weights.push(opt_ptr(params, &format!("{p}.feed_forward2.up_proj.bias")));
            layer_weights.push(opt_ptr(
                params,
                &format!("{p}.feed_forward2.down_proj.bias"),
            ));

            // 27..28: BN-folded depthwise conv weight & bias
            layer_weights.push(dw_w.handle.0);
            layer_weights.push(dw_b.handle.0);
        }

        let out_norm_w = req_ptr(params, "model.encoder.out_norm.weight")?;
        let bridge_w = req_ptr(params, "model.decoder.proj.weight")?;
        let bridge_s = opt_ptr(params, "model.decoder.proj.scales");
        let bridge_b = opt_ptr(params, "model.decoder.proj.biases");

        let num_dec_layers = dec.num_hidden_layers;
        let mut cross_kv_weights = Vec::with_capacity(num_dec_layers * 3);
        let mut cross_kv_scales = Vec::with_capacity(num_dec_layers * 2);
        let mut cross_kv_biases = Vec::with_capacity(num_dec_layers * 2);
        for d in 0..num_dec_layers {
            let p = format!("model.decoder.layers.{d}.encoder_attn");
            cross_kv_weights.push(req_ptr(params, &format!("{p}.k_proj.weight"))?);
            cross_kv_weights.push(req_ptr(params, &format!("{p}.v_proj.weight"))?);
            cross_kv_weights.push(req_ptr(params, &format!("{p}.k_norm.weight"))?);
            cross_kv_scales.push(opt_ptr(params, &format!("{p}.k_proj.scales")));
            cross_kv_scales.push(opt_ptr(params, &format!("{p}.v_proj.scales")));
            cross_kv_biases.push(opt_ptr(params, &format!("{p}.k_proj.biases")));
            cross_kv_biases.push(opt_ptr(params, &format!("{p}.v_proj.biases")));
        }

        let (ts_layer, bnd_layer) = match config.alignment_head_config.as_ref() {
            Some(a) => (a.word_timestamp_layer as i32, a.word_boundary_layer as i32),
            None => (-1, -1),
        };
        let quant_mode_c = CString::new(loaded.quant.mode.as_str()).map_err(|_| {
            Error::from_reason("Cohere-ASR v2 quantization mode contains interior NUL")
        })?;

        let plan = unsafe {
            sys::mlx_cohere_asr_encoder_plan_create(
                subsampler_ptrs.as_ptr(),
                sub_lin_scales,
                sub_lin_biases,
                layer_weights.as_ptr(),
                layer_q_scales.as_ptr(),
                layer_q_biases.as_ptr(),
                out_norm_w,
                bridge_w,
                bridge_s,
                bridge_b,
                cross_kv_weights.as_ptr(),
                cross_kv_scales.as_ptr(),
                cross_kv_biases.as_ptr(),
                num_layers as i32,
                num_dec_layers as i32,
                enc.hidden_size as i32,
                enc.num_attention_heads as i32,
                enc.head_dim() as i32,
                enc.intermediate_size as i32,
                enc.conv_kernel_size as i32,
                enc.subsampling_conv_channels as i32,
                enc.rope_theta() as f32,
                enc.rms_norm_eps as f32,
                enc.feed_forward_residual_scale as f32,
                ts_layer,
                bnd_layer,
                dec.num_attention_heads as i32,
                dec.head_dim() as i32,
                loaded.quant.group_size,
                loaded.quant.bits,
                quant_mode_c.as_ptr(),
            )
        };
        if plan.is_null() {
            return Err(Error::from_reason(
                "Failed to build fused C++ Cohere-ASR v2 encoder plan",
            ));
        }

        Ok(Self {
            plan,
            model_dtype: loaded.model_dtype,
            num_dec_layers,
        })
    }

    /// Execute the entire FastConformer encoder, encoder-decoder bridge, and
    /// cross-attention `(K_normed, V)` precompute in **1 FFI call** (lazy, zero sync).
    pub fn forward(
        &self,
        mel_f32: &MxArray,
        want_timestamp_tap: bool,
        want_boundary_tap: bool,
    ) -> Result<CohereEncoderOutput> {
        let mel = if mel_f32.dtype()? == self.model_dtype {
            mel_f32.clone()
        } else {
            mel_f32.astype(self.model_dtype)?
        };

        let mut out_cross_k = vec![std::ptr::null_mut(); self.num_dec_layers];
        let mut out_cross_v = vec![std::ptr::null_mut(); self.num_dec_layers];
        let mut out_tap_ts: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_tap_bnd: *mut sys::mlx_array = std::ptr::null_mut();

        let ok = unsafe {
            sys::mlx_cohere_asr_encoder_plan_forward(
                self.plan,
                mel.handle.0,
                want_timestamp_tap,
                want_boundary_tap,
                out_cross_k.as_mut_ptr(),
                out_cross_v.as_mut_ptr(),
                if want_timestamp_tap {
                    &mut out_tap_ts
                } else {
                    std::ptr::null_mut()
                },
                if want_boundary_tap {
                    &mut out_tap_bnd
                } else {
                    std::ptr::null_mut()
                },
            )
        };
        if !ok {
            return Err(Error::from_reason(
                "mlx_cohere_asr_encoder_plan_forward failed",
            ));
        }

        let mut cross_k = Vec::with_capacity(self.num_dec_layers);
        let mut cross_v = Vec::with_capacity(self.num_dec_layers);
        for d in 0..self.num_dec_layers {
            cross_k.push(MxArray::from_handle(out_cross_k[d], "cohere_enc_cross_k")?);
            cross_v.push(MxArray::from_handle(out_cross_v[d], "cohere_enc_cross_v")?);
        }
        let tap_timestamp = if !out_tap_ts.is_null() {
            Some(MxArray::from_handle(
                out_tap_ts,
                "cohere_enc_tap_timestamp",
            )?)
        } else {
            None
        };
        let tap_boundary = if !out_tap_bnd.is_null() {
            Some(MxArray::from_handle(
                out_tap_bnd,
                "cohere_enc_tap_boundary",
            )?)
        } else {
            None
        };

        Ok(CohereEncoderOutput {
            cross_k,
            cross_v,
            tap_timestamp,
            tap_boundary,
        })
    }
}
