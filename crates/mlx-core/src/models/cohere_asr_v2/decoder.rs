use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;
use std::time::Instant;

use mlx_sys as sys;
use napi::bindgen_prelude::{Error, Result};

use crate::array::MxArray;

use super::config::CohereAsrV2Config;
use super::weights::LoadedCohereWeights;

/// Autoregressive decode scheduling policy (zero CPU<->GPU bubbles on Metal and CUDA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CohereDecodeMode {
    /// Metal: double-buffered multi-step `async_eval` waves (1 CB per 2-3 tokens, zero GPU gaps).
    MetalAsyncOverlap,
    /// CUDA: read token 0 immediately (exact TTFT & immediate EOS), then batch multi-step waves.
    BatchedSync,
    /// CPU fallback: synchronous 1-token steps.
    SequentialSync,
}

impl CohereDecodeMode {
    pub fn default_for_host() -> Self {
        if crate::accelerator::host_has_metal() {
            Self::MetalAsyncOverlap
        } else if crate::accelerator::cuda_ops_available() {
            Self::BatchedSync
        } else {
            Self::SequentialSync
        }
    }
}

/// Synchronously drain an already-submitted GPU wave before exiting early
/// (EOS, `max_tokens`, cancellation, or error) so no speculative Metal work
/// outlives `greedy_decode`.
fn drain_wave(wave: &MxArray) {
    let _ = MxArray::eval_arrays_with_context(&[wave], "cohere_asr_v2_drain_wave");
}

/// RAII guard for an asynchronously submitted GPU wave.
///
/// Consuming the wave via [`Self::wait`] evaluates it with checked error
/// propagation and disarms the guard. Dropping the guard on any early exit
/// (EOS, `max_tokens`, cancellation, or error) drains the in-flight GPU work
/// via [`drain_wave`] before `greedy_decode` returns.
struct InFlightWave(Option<MxArray>);

impl InFlightWave {
    fn submit(wave: MxArray, context: &str) -> Result<Self> {
        // Checked non-blocking `async_eval_arrays_with_context` on Metal;
        // checked synchronous `eval_arrays_with_context` off Metal.
        MxArray::flush_graph_barrier_with_context(&[&wave], context)?;
        Ok(Self(Some(wave)))
    }

    fn array(&self) -> Result<&MxArray> {
        self.0
            .as_ref()
            .ok_or_else(|| Error::from_reason("Cohere-ASR v2 in-flight wave already consumed"))
    }

    fn wait(mut self, context: &str) -> Result<MxArray> {
        let eval_res = match self.0.as_ref() {
            Some(wave) => MxArray::eval_arrays_with_context(&[wave], context),
            None => Err(Error::from_reason(
                "Cohere-ASR v2 in-flight wave already consumed",
            )),
        };
        eval_res?;
        self.0
            .take()
            .ok_or_else(|| Error::from_reason("Cohere-ASR v2 in-flight wave already consumed"))
    }
}

impl Drop for InFlightWave {
    fn drop(&mut self) {
        if let Some(ref wave) = self.0 {
            drain_wave(wave);
        }
    }
}

/// Exclusive slab-allocated decoder self-attention KV cache.
pub struct CohereSelfKvCache {
    keys: Vec<Option<MxArray>>,
    values: Vec<Option<MxArray>>,
    offset: usize,
}

impl CohereSelfKvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            keys: vec![None; num_layers],
            values: vec![None; num_layers],
            offset: 0,
        }
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    fn is_exclusive(&self) -> bool {
        self.keys
            .iter()
            .chain(self.values.iter())
            .all(|slot| match slot {
                Some(arr) => Arc::strong_count(&arr.handle) == 1,
                None => true,
            })
    }
}

/// Hardware-optimized single-FFI C++ cross-attention Transformer decoder plan.
pub struct FusedCohereDecoder {
    plan: *mut sys::mlx_cohere_asr_decoder_plan,
    num_layers: usize,
    /// Pre-materialized `[1]` int32 position offset scalars (zero H2D per decode step).
    offset_scalars: Vec<MxArray>,
}

// SAFETY: Confined exclusively to the dedicated `ModelThread`.
unsafe impl Send for FusedCohereDecoder {}

impl Drop for FusedCohereDecoder {
    fn drop(&mut self) {
        if !self.plan.is_null() {
            unsafe { sys::mlx_cohere_asr_decoder_plan_destroy(self.plan) };
            self.plan = std::ptr::null_mut();
        }
    }
}

fn req_ptr(params: &HashMap<String, MxArray>, key: &str) -> Result<*mut sys::mlx_array> {
    params
        .get(key)
        .map(|a| a.handle.0)
        .ok_or_else(|| Error::from_reason(format!("Cohere-ASR v2 decoder missing tensor '{key}'")))
}

fn opt_ptr(params: &HashMap<String, MxArray>, key: &str) -> *mut sys::mlx_array {
    params
        .get(key)
        .map(|a| a.handle.0)
        .unwrap_or(std::ptr::null_mut())
}

impl FusedCohereDecoder {
    pub fn from_loaded(config: &CohereAsrV2Config, loaded: &LoadedCohereWeights) -> Result<Self> {
        let dec = &config.decoder_config;
        let params = &loaded.params;
        let num_layers = dec.num_hidden_layers;

        let embed_w = req_ptr(params, "model.decoder.embed_tokens.weight")?;
        let embed_s = opt_ptr(params, "model.decoder.embed_tokens.scales");
        let embed_b = opt_ptr(params, "model.decoder.embed_tokens.biases");
        let final_norm_w = req_ptr(params, "model.decoder.norm.weight")?;

        let mut layer_weights = Vec::with_capacity(num_layers * 15);
        let mut layer_q_scales = Vec::with_capacity(num_layers * 9);
        let mut layer_q_biases = Vec::with_capacity(num_layers * 9);

        for i in 0..num_layers {
            let p = format!("model.decoder.layers.{i}");
            // 0..5: norms
            layer_weights.push(req_ptr(params, &format!("{p}.input_layernorm.weight"))?);
            layer_weights.push(req_ptr(
                params,
                &format!("{p}.post_attention_layernorm.weight"),
            )?);
            layer_weights.push(req_ptr(params, &format!("{p}.final_layernorm.weight"))?);
            layer_weights.push(req_ptr(params, &format!("{p}.self_attn.q_norm.weight"))?);
            layer_weights.push(req_ptr(params, &format!("{p}.self_attn.k_norm.weight"))?);
            layer_weights.push(req_ptr(params, &format!("{p}.encoder_attn.q_norm.weight"))?);

            // 6..14: 9 linear weights (+ matching quant scales/biases)
            let lin_prefixes = [
                format!("{p}.self_attn.q_proj"),
                format!("{p}.self_attn.k_proj"),
                format!("{p}.self_attn.v_proj"),
                format!("{p}.self_attn.o_proj"),
                format!("{p}.encoder_attn.q_proj"),
                format!("{p}.encoder_attn.o_proj"),
                format!("{p}.mlp.gate_proj"),
                format!("{p}.mlp.up_proj"),
                format!("{p}.mlp.down_proj"),
            ];
            for lp in &lin_prefixes {
                layer_weights.push(req_ptr(params, &format!("{lp}.weight"))?);
                layer_q_scales.push(opt_ptr(params, &format!("{lp}.scales")));
                layer_q_biases.push(opt_ptr(params, &format!("{lp}.biases")));
            }
        }

        let quant_mode_c = CString::new(loaded.quant.mode.as_str()).map_err(|_| {
            Error::from_reason("Cohere-ASR v2 quantization mode contains interior NUL")
        })?;

        // Pre-build & materialize RoPE offset scalars BEFORE allocating
        // the native C++ plan so any error here cannot leak the raw plan pointer.
        // Cap eager allocation to a fixed ceiling so a checkpoint with a huge
        // `max_position_embeddings` cannot exhaust RAM or stall load; positions
        // beyond the cache fall back to on-demand `MxArray::from_int32` in `step()`.
        const MAX_EAGER_OFFSET_SCALARS: usize = 4096;
        let eager_offsets = dec
            .max_position_embeddings
            .saturating_add(16)
            .clamp(1040, MAX_EAGER_OFFSET_SCALARS);
        let mut offset_scalars = Vec::with_capacity(eager_offsets);
        for pos in 0..(eager_offsets as i32) {
            offset_scalars.push(MxArray::from_int32(&[pos], &[1])?);
        }
        for chunk in offset_scalars.chunks(64) {
            let refs: Vec<&MxArray> = chunk.iter().collect();
            MxArray::eval_arrays(&refs)?;
        }

        let plan = unsafe {
            sys::mlx_cohere_asr_decoder_plan_create(
                embed_w,
                embed_s,
                embed_b,
                layer_weights.as_ptr(),
                layer_q_scales.as_ptr(),
                layer_q_biases.as_ptr(),
                final_norm_w,
                num_layers as i32,
                dec.hidden_size as i32,
                dec.num_attention_heads as i32,
                dec.num_key_value_heads as i32,
                dec.head_dim() as i32,
                dec.intermediate_size as i32,
                config.vocab_size as i32,
                dec.rope_theta() as f32,
                dec.rms_norm_eps as f32,
                loaded.quant.group_size,
                loaded.quant.bits,
                quant_mode_c.as_ptr(),
            )
        };
        if plan.is_null() {
            return Err(Error::from_reason(
                "Failed to build fused C++ Cohere-ASR v2 decoder plan",
            ));
        }

        Ok(Self {
            plan,
            num_layers,
            offset_scalars,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Execute one fused decoder step (prefill `[1, 6]` or single-token `[1, 1]`)
    /// in **1 FFI call** with in-place KV cache updates.
    ///
    /// When `return_argmax == true`, returns lazy `[1, 1]` `uint32` greedy token ID.
    /// When `return_argmax == false`, returns lazy `[1, 1, vocab]` logits.
    pub fn step(
        &self,
        input_ids: &MxArray,
        kv: &mut CohereSelfKvCache,
        cross_k: &[MxArray],
        cross_v: &[MxArray],
        min_kv_capacity: usize,
        return_argmax: bool,
    ) -> Result<MxArray> {
        if cross_k.len() != self.num_layers || cross_v.len() != self.num_layers {
            return Err(Error::from_reason(format!(
                "Cohere-ASR v2 cross-KV layer count mismatch: expected {}, got {}/{}",
                self.num_layers,
                cross_k.len(),
                cross_v.len()
            )));
        }

        let ids_2d = match input_ids.ndim()? {
            1 => input_ids.reshape(&[1, input_ids.shape_at(0)?])?,
            2 => input_ids.clone(),
            other => {
                return Err(Error::from_reason(format!(
                    "Cohere-ASR v2 decoder expects 1D or 2D input_ids, got {other}D"
                )));
            }
        };

        let cache_idx_i32 = i32::try_from(kv.offset).map_err(|_| {
            Error::from_reason(format!(
                "Cohere-ASR v2 decoder kv.offset ({}) overflows i32",
                kv.offset
            ))
        })?;
        let min_kv_capacity_i32 = i32::try_from(min_kv_capacity).map_err(|_| {
            Error::from_reason(format!(
                "Cohere-ASR v2 decoder min_kv_capacity ({min_kv_capacity}) overflows i32"
            ))
        })?;

        let rope_offset_owned;
        let rope_offset: &MxArray = if kv.offset < self.offset_scalars.len() {
            &self.offset_scalars[kv.offset]
        } else {
            rope_offset_owned = MxArray::from_int32(&[cache_idx_i32], &[1])?;
            &rope_offset_owned
        };

        let exclusive = kv.is_exclusive();
        let mut kv_k_in = Vec::with_capacity(self.num_layers);
        let mut kv_v_in = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            kv_k_in.push(
                kv.keys[i]
                    .as_ref()
                    .map(|a| a.handle.0)
                    .unwrap_or(std::ptr::null_mut()),
            );
            kv_v_in.push(
                kv.values[i]
                    .as_ref()
                    .map(|a| a.handle.0)
                    .unwrap_or(std::ptr::null_mut()),
            );
        }
        let cross_k_ptrs: Vec<*mut sys::mlx_array> = cross_k.iter().map(|a| a.handle.0).collect();
        let cross_v_ptrs: Vec<*mut sys::mlx_array> = cross_v.iter().map(|a| a.handle.0).collect();

        let mut out_result: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_kv_k = vec![std::ptr::null_mut(); self.num_layers];
        let mut out_kv_v = vec![std::ptr::null_mut(); self.num_layers];
        let mut out_cache_idx: i32 = 0;

        let ok = unsafe {
            sys::mlx_cohere_asr_decoder_plan_step(
                self.plan,
                ids_2d.handle.0,
                kv_k_in.as_ptr(),
                kv_v_in.as_ptr(),
                cross_k_ptrs.as_ptr(),
                cross_v_ptrs.as_ptr(),
                cache_idx_i32,
                rope_offset.handle.0,
                exclusive,
                min_kv_capacity_i32,
                return_argmax,
                &mut out_result,
                out_kv_k.as_mut_ptr(),
                out_kv_v.as_mut_ptr(),
                &mut out_cache_idx,
            )
        };
        if !ok {
            return Err(Error::from_reason(
                "mlx_cohere_asr_decoder_plan_step failed",
            ));
        }

        // Update KV handles in-place when exclusive so `Arc::strong_count` stays 1.
        for i in 0..self.num_layers {
            if let Some(ref mut existing) = kv.keys[i] {
                if let Some(h) = Arc::get_mut(&mut existing.handle) {
                    unsafe { h.overwrite(out_kv_k[i]) };
                } else {
                    kv.keys[i] = Some(MxArray::from_handle(out_kv_k[i], "cohere_dec_kv_k")?);
                }
            } else {
                kv.keys[i] = Some(MxArray::from_handle(out_kv_k[i], "cohere_dec_kv_k")?);
            }
            if let Some(ref mut existing) = kv.values[i] {
                if let Some(h) = Arc::get_mut(&mut existing.handle) {
                    unsafe { h.overwrite(out_kv_v[i]) };
                } else {
                    kv.values[i] = Some(MxArray::from_handle(out_kv_v[i], "cohere_dec_kv_v")?);
                }
            } else {
                kv.values[i] = Some(MxArray::from_handle(out_kv_v[i], "cohere_dec_kv_v")?);
            }
        }
        let result = MxArray::from_handle(out_result, "cohere_dec_result")?;
        kv.offset = usize::try_from(out_cache_idx).map_err(|_| {
            Error::from_reason(format!(
                "Cohere-ASR v2 decoder returned negative cache index ({out_cache_idx})"
            ))
        })?;

        Ok(result)
    }

    /// Execute `num_steps` fused autoregressive greedy decode steps in **1 FFI call**
    /// with in-place KV cache updates.
    ///
    /// Returns a lazy `[1, num_steps]` `uint32` array of generated token IDs.
    pub fn step_many(
        &self,
        start_token: &MxArray,
        num_steps: usize,
        kv: &mut CohereSelfKvCache,
        cross_k: &[MxArray],
        cross_v: &[MxArray],
        min_kv_capacity: usize,
    ) -> Result<MxArray> {
        if num_steps == 0 {
            return Err(Error::from_reason(
                "Cohere-ASR v2 decoder step_many requires num_steps >= 1",
            ));
        }
        if cross_k.len() != self.num_layers || cross_v.len() != self.num_layers {
            return Err(Error::from_reason(format!(
                "Cohere-ASR v2 cross-KV layer count mismatch: expected {}, got {}/{}",
                self.num_layers,
                cross_k.len(),
                cross_v.len()
            )));
        }
        let num_steps_i32 = i32::try_from(num_steps).map_err(|_| {
            Error::from_reason(format!(
                "Cohere-ASR v2 decoder num_steps ({num_steps}) overflows i32"
            ))
        })?;
        let cache_idx_i32 = i32::try_from(kv.offset).map_err(|_| {
            Error::from_reason(format!(
                "Cohere-ASR v2 decoder kv.offset ({}) overflows i32",
                kv.offset
            ))
        })?;
        let min_kv_capacity_i32 = i32::try_from(min_kv_capacity).map_err(|_| {
            Error::from_reason(format!(
                "Cohere-ASR v2 decoder min_kv_capacity ({min_kv_capacity}) overflows i32"
            ))
        })?;

        let start_2d = match start_token.ndim()? {
            1 if start_token.shape_at(0)? == 1 => start_token.reshape(&[1, 1])?,
            2 if start_token.shape_at(0)? == 1 && start_token.shape_at(1)? == 1 => {
                start_token.clone()
            }
            other => {
                return Err(Error::from_reason(format!(
                    "Cohere-ASR v2 decoder step_many expects [1] or [1, 1] start_token, got {other}D"
                )));
            }
        };

        let exclusive = kv.is_exclusive();
        let mut kv_k_in = Vec::with_capacity(self.num_layers);
        let mut kv_v_in = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            kv_k_in.push(
                kv.keys[i]
                    .as_ref()
                    .map(|a| a.handle.0)
                    .unwrap_or(std::ptr::null_mut()),
            );
            kv_v_in.push(
                kv.values[i]
                    .as_ref()
                    .map(|a| a.handle.0)
                    .unwrap_or(std::ptr::null_mut()),
            );
        }
        let cross_k_ptrs: Vec<*mut sys::mlx_array> = cross_k.iter().map(|a| a.handle.0).collect();
        let cross_v_ptrs: Vec<*mut sys::mlx_array> = cross_v.iter().map(|a| a.handle.0).collect();

        let mut out_tokens: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_kv_k = vec![std::ptr::null_mut(); self.num_layers];
        let mut out_kv_v = vec![std::ptr::null_mut(); self.num_layers];
        let mut out_cache_idx: i32 = 0;

        let ok = unsafe {
            sys::mlx_cohere_asr_decoder_plan_decode_steps(
                self.plan,
                start_2d.handle.0,
                num_steps_i32,
                kv_k_in.as_ptr(),
                kv_v_in.as_ptr(),
                cross_k_ptrs.as_ptr(),
                cross_v_ptrs.as_ptr(),
                cache_idx_i32,
                exclusive,
                min_kv_capacity_i32,
                &mut out_tokens,
                out_kv_k.as_mut_ptr(),
                out_kv_v.as_mut_ptr(),
                &mut out_cache_idx,
            )
        };
        if !ok {
            return Err(Error::from_reason(
                "mlx_cohere_asr_decoder_plan_decode_steps failed",
            ));
        }

        // Update KV handles in-place when exclusive so `Arc::strong_count` stays 1.
        for i in 0..self.num_layers {
            if let Some(ref mut existing) = kv.keys[i] {
                if let Some(h) = Arc::get_mut(&mut existing.handle) {
                    unsafe { h.overwrite(out_kv_k[i]) };
                } else {
                    kv.keys[i] = Some(MxArray::from_handle(out_kv_k[i], "cohere_dec_kv_k")?);
                }
            } else {
                kv.keys[i] = Some(MxArray::from_handle(out_kv_k[i], "cohere_dec_kv_k")?);
            }
            if let Some(ref mut existing) = kv.values[i] {
                if let Some(h) = Arc::get_mut(&mut existing.handle) {
                    unsafe { h.overwrite(out_kv_v[i]) };
                } else {
                    kv.values[i] = Some(MxArray::from_handle(out_kv_v[i], "cohere_dec_kv_v")?);
                }
            } else {
                kv.values[i] = Some(MxArray::from_handle(out_kv_v[i], "cohere_dec_kv_v")?);
            }
        }
        let tokens = MxArray::from_handle(out_tokens, "cohere_dec_tokens")?;
        kv.offset = usize::try_from(out_cache_idx).map_err(|_| {
            Error::from_reason(format!(
                "Cohere-ASR v2 decoder returned negative cache index ({out_cache_idx})"
            ))
        })?;

        Ok(tokens)
    }

    /// Zero-bubble greedy autoregressive decode from the 6-token prompt.
    ///
    /// Returns `(generated_token_ids, hit_eos, first_token_at)`.
    pub fn greedy_decode(
        &self,
        prompt_ids: &[u32],
        eos_token_id: u32,
        max_tokens: usize,
        cross_k: &[MxArray],
        cross_v: &[MxArray],
        mode: CohereDecodeMode,
        check_cancelled: impl Fn() -> Result<()>,
    ) -> Result<(Vec<u32>, bool, Instant)> {
        if max_tokens == 0 {
            return Ok((Vec::new(), false, Instant::now()));
        }
        check_cancelled()?;

        let mut kv = CohereSelfKvCache::new(self.num_layers);
        let min_kv_cap = prompt_ids
            .len()
            .checked_add(max_tokens.min(512))
            .and_then(|v| v.checked_next_multiple_of(256))
            .ok_or_else(|| Error::from_reason("Cohere-ASR v2 KV cache capacity overflows usize"))?;
        let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
        let prompt_arr = MxArray::from_int32(&prompt_i32, &[1, prompt_i32.len() as i64])?;

        // Prefill prompt -> lazy `[1, 1]` uint32 first token.
        let mut next = self.step(&prompt_arr, &mut kv, cross_k, cross_v, min_kv_cap, true)?;
        let mut generated = Vec::with_capacity(max_tokens.min(256));

        match mode {
            CohereDecodeMode::MetalAsyncOverlap => {
                // Step 0: submit prefill immediately while we build Wave 1 on CPU.
                // `WAVE_K = 2` fits in 1 single CB on both 2.0 (150 <= 150 dispatches) and
                // Nano (78 <= 150 dispatches), halving CB/FFI/sync counts while keeping EOS
                // overshoot <= 1 token (empirically fastest vs k=1,3,4 on both models).
                // Every submitted wave is wrapped in `InFlightWave` so EVERY early exit
                // (EOS, `max_tokens`, cancellation, or error) drains in-flight GPU work
                // before `greedy_decode` returns.
                const WAVE_K: usize = 2;
                let prefill = InFlightWave::submit(next, "cohere_asr_v2_prefill")?;

                if max_tokens == 1 {
                    check_cancelled()?;
                    let tok0 = prefill.wait("cohere_asr_v2_prefill")?.item_at_uint32(0)?;
                    let first_token_at = Instant::now();
                    if tok0 == eos_token_id {
                        return Ok((generated, true, first_token_at));
                    }
                    generated.push(tok0);
                    return Ok((generated, false, first_token_at));
                }

                // Overlap Wave 1 build & async submission behind Prefill GPU execution.
                check_cancelled()?;
                let first_k = (max_tokens - 1).min(WAVE_K);
                let wave1 = self.step_many(
                    prefill.array()?,
                    first_k,
                    &mut kv,
                    cross_k,
                    cross_v,
                    min_kv_cap,
                )?;
                let mut cur_wave = InFlightWave::submit(wave1, "cohere_asr_v2_decode_wave")?;
                let mut cur_k = first_k;

                // Read token 0 immediately (exact TTFT & immediate EOS return).
                // On any error or EOS here, `cur_wave`'s Drop drains Wave 1 before returning.
                let tok0 = prefill.wait("cohere_asr_v2_prefill")?.item_at_uint32(0)?;
                let first_token_at = Instant::now();
                if tok0 == eos_token_id {
                    return Ok((generated, true, first_token_at));
                }
                generated.push(tok0);

                // Double-buffered multi-step wave loop: keep `next_wave` queued on GPU
                // while synchronizing and reading `cur_wave` in one host sync.
                loop {
                    check_cancelled()?;
                    let after_cur = generated.len() + cur_k;
                    let next_wave = if after_cur < max_tokens {
                        let next_k = (max_tokens - after_cur).min(WAVE_K);
                        let last_tok =
                            cur_wave
                                .array()?
                                .slice_axis(1, (cur_k - 1) as i64, cur_k as i64)?;
                        let w = self
                            .step_many(&last_tok, next_k, &mut kv, cross_k, cross_v, min_kv_cap)?;
                        Some((
                            InFlightWave::submit(w, "cohere_asr_v2_decode_wave")?,
                            next_k,
                        ))
                    } else {
                        None
                    };

                    // Checked completion wait before reading host buffer; on error, EOS,
                    // or `max_tokens`, `next_wave`'s Drop drains any speculative wave.
                    let cur_arr = cur_wave.wait("cohere_asr_v2_decode_wave")?;
                    let wave_toks = cur_arr.to_uint32()?;
                    for &token in wave_toks.iter().take(cur_k) {
                        if token == eos_token_id {
                            return Ok((generated, true, first_token_at));
                        }
                        generated.push(token);
                        if generated.len() == max_tokens {
                            return Ok((generated, false, first_token_at));
                        }
                    }

                    match next_wave {
                        Some((w, nk)) => {
                            cur_wave = w;
                            cur_k = nk;
                        }
                        None => break,
                    }
                }
                Ok((generated, false, first_token_at))
            }
            CohereDecodeMode::BatchedSync => {
                // Read token 0 immediately so TTFT (`prefill_ms`) stays exact and
                // immediate EOS pays zero extra steps.
                check_cancelled()?;
                MxArray::eval_arrays_with_context(&[&next], "cohere_asr_v2_prefill")?;
                let tok0 = next.item_at_uint32(0)?;
                let first_token_at = Instant::now();
                if tok0 == eos_token_id {
                    return Ok((generated, true, first_token_at));
                }
                generated.push(tok0);

                let target_batch = if max_tokens <= 32 { 2 } else { 4 };
                let mut last_tok = next;
                while generated.len() < max_tokens {
                    check_cancelled()?;
                    let remaining = max_tokens - generated.len();
                    let batch = remaining.min(target_batch);
                    let wave =
                        self.step_many(&last_tok, batch, &mut kv, cross_k, cross_v, min_kv_cap)?;
                    MxArray::eval_arrays_with_context(&[&wave], "cohere_asr_v2_decode_batch")?;
                    let wave_toks = wave.to_uint32()?;
                    for &token in wave_toks.iter().take(batch) {
                        if token == eos_token_id {
                            return Ok((generated, true, first_token_at));
                        }
                        generated.push(token);
                    }
                    if generated.len() < max_tokens {
                        last_tok = wave.slice_axis(1, (batch - 1) as i64, batch as i64)?;
                    }
                }
                Ok((generated, false, first_token_at))
            }
            CohereDecodeMode::SequentialSync => {
                let mut first_token_at = None;
                for index in 0..max_tokens {
                    check_cancelled()?;
                    let ctx = if index == 0 {
                        "cohere_asr_v2_prefill"
                    } else {
                        "cohere_asr_v2_decode_step"
                    };
                    MxArray::eval_arrays_with_context(&[&next], ctx)?;
                    let token = next.item_at_uint32(0)?;
                    let first_at = *first_token_at.get_or_insert_with(Instant::now);
                    if token == eos_token_id {
                        return Ok((generated, true, first_at));
                    }
                    generated.push(token);
                    if index + 1 < max_tokens {
                        next = self.step(&next, &mut kv, cross_k, cross_v, min_kv_cap, true)?;
                    }
                }
                Ok((
                    generated,
                    false,
                    first_token_at.unwrap_or_else(Instant::now),
                ))
            }
        }
    }
}
