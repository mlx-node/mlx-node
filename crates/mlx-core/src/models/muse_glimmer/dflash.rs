//! Meta DFlash (v1.0) companion for Muse-Glimmer.
//!
//! The drafter consumes five post-layer target residuals, projects them into a
//! context stream, and predicts a 16-token block in one non-causal forward.
//! It shares the target token embedding and LM head.

use napi::bindgen_prelude::*;
use rand::Rng;

use crate::array::attention::scaled_dot_product_attention;
use crate::array::{DType, MxArray};
use crate::engine::dspark_turn::{non_causal_sliding_mask, parallel_query_ids};
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Embedding, RMSNorm, RoPE};
use crate::sampling::{SamplingConfig, is_greedy_temperature, sampling_distribution};
use crate::transformer::HybridLayerCache;

use super::config::{MuseGlimmerDFlashConfig, MuseGlimmerTextConfig};
use super::mlp::MuseGlimmerMlp;

pub(crate) struct DFlashAttention {
    q_proj: LinearProj,
    k_proj: LinearProj,
    v_proj: LinearProj,
    o_proj: LinearProj,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    rope: RoPE,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    sliding_window: i64,
}

impl DFlashAttention {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        config: &MuseGlimmerDFlashConfig,
        q_proj: LinearProj,
        k_proj: LinearProj,
        v_proj: LinearProj,
        o_proj: LinearProj,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            // The official DFlash GGUF intentionally keeps HF's half-split
            // Q/K rows; unlike the target GGUF it is not unpermuted.
            rope: RoPE::new(
                config.head_dim as i32,
                Some(false),
                Some(config.rope_theta as f64),
                None,
            ),
            num_heads: config.num_attention_heads as i64,
            num_kv_heads: config.num_key_value_heads as i64,
            head_dim: config.head_dim as i64,
            sliding_window: config.sliding_window as i64,
        }
    }

    fn project_context(&self, x: &MxArray, base: i32) -> Result<(MxArray, MxArray)> {
        let batch = x.shape_at(0)?;
        let seq = x.shape_at(1)?;
        let keys =
            self.k_proj
                .forward(x)?
                .reshape(&[batch, seq, self.num_kv_heads, self.head_dim])?;
        let keys = self.k_norm.forward(&keys)?.transpose(Some(&[0, 2, 1, 3]))?;
        let keys = self.rope.forward(&keys, Some(base))?;
        let values = self
            .v_proj
            .forward(x)?
            .reshape(&[batch, seq, self.num_kv_heads, self.head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        Ok((keys, values))
    }

    fn forward(
        &self,
        x: &MxArray,
        context: Option<&(MxArray, MxArray)>,
        context_base: i32,
        query_base: i32,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq = x.shape_at(1)?;
        let q_4d = self
            .q_proj
            .forward(x)?
            .reshape(&[batch, seq, self.num_heads, self.head_dim])?;
        let k_4d =
            self.k_proj
                .forward(x)?
                .reshape(&[batch, seq, self.num_kv_heads, self.head_dim])?;
        let block_values = self
            .v_proj
            .forward(x)?
            .reshape(&[batch, seq, self.num_kv_heads, self.head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;

        // R3: fused QK-Norm + RoPE in one Metal/CUDA dispatch when eligible.
        let fused_qk = if self.q_norm.eps_f32() == self.k_norm.eps_f32() {
            let offsets = MxArray::from_int32(&vec![query_base; batch as usize], &[batch])?;
            crate::kernels::attention::qk_norm_rope_offsets(
                &q_4d,
                &k_4d,
                self.q_norm.weight(),
                self.k_norm.weight(),
                &offsets,
                self.q_norm.eps_f32(),
                self.rope.base,
                self.rope.scale,
                self.rope.dims,
            )?
        } else {
            None
        };
        let (queries, block_keys) = match fused_qk {
            Some(pair) => pair,
            None => {
                let q = self.q_norm.forward(&q_4d)?.transpose(Some(&[0, 2, 1, 3]))?;
                let k = self.k_norm.forward(&k_4d)?.transpose(Some(&[0, 2, 1, 3]))?;
                (
                    self.rope.forward(&q, Some(query_base))?,
                    self.rope.forward(&k, Some(query_base))?,
                )
            }
        };

        let (keys, values, key_base) = match context {
            Some((context_keys, context_values)) => (
                MxArray::concatenate(context_keys, &block_keys, 2)?,
                MxArray::concatenate(context_values, &block_values, 2)?,
                context_base,
            ),
            None => (block_keys, block_values, query_base),
        };
        let key_len = keys.shape_at(2)?;
        let mask =
            non_causal_sliding_mask(query_base, seq, key_base, key_len, self.sliding_window)?;
        let attended = scaled_dot_product_attention(
            &queries,
            &keys,
            &values,
            1.0 / (self.head_dim as f64).sqrt(),
            mask.as_ref(),
        )?
        .transpose(Some(&[0, 2, 1, 3]))?
        .reshape(&[batch, seq, self.num_heads * self.head_dim])?;
        self.o_proj.forward(&attended)
    }
}

pub(crate) struct DFlashLayer {
    attention: DFlashAttention,
    mlp: MuseGlimmerMlp,
    input_norm: RMSNorm,
    post_attention_norm: RMSNorm,
}

impl DFlashLayer {
    pub(crate) fn new(
        attention: DFlashAttention,
        mlp: MuseGlimmerMlp,
        input_norm: RMSNorm,
        post_attention_norm: RMSNorm,
    ) -> Self {
        Self {
            attention,
            mlp,
            input_norm,
            post_attention_norm,
        }
    }

    fn forward(
        &self,
        x: &MxArray,
        context: Option<&(MxArray, MxArray)>,
        context_base: i32,
        query_base: i32,
    ) -> Result<MxArray> {
        let attention = self.attention.forward(
            &self.input_norm.forward(x)?,
            context,
            context_base,
            query_base,
        )?;
        // R4: fused residual add + post_attention_norm in one GPU dispatch.
        let (hidden, normed_ffn) =
            match self.post_attention_norm.forward_residual_add(x, &attention) {
                Some(pair) => pair,
                None => {
                    let h = x.add(&attention)?;
                    let n = self.post_attention_norm.forward(&h)?;
                    (h, n)
                }
            };
        let mlp = self.mlp.forward(&normed_ffn)?;
        hidden.add(&mlp)
    }
}

pub(crate) struct DFlashContextCache {
    layers: Vec<HybridLayerCache>,
    logical_len: i32,
}

impl DFlashContextCache {
    pub(crate) fn new_at(config: &MuseGlimmerDFlashConfig, logical_len: i32) -> Self {
        Self {
            layers: (0..config.num_hidden_layers)
                .map(|_| HybridLayerCache::new_sliding(config.sliding_window as i32))
                .collect(),
            logical_len,
        }
    }

    pub(crate) fn append(
        &mut self,
        model: &DFlashModel,
        fused_context: &MxArray,
        base: i32,
    ) -> Result<()> {
        if base != self.logical_len {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer DFlash context append starts at {base}, expected {}",
                self.logical_len
            )));
        }
        let rows = fused_context.shape_at(1)? as i32;
        for (layer, cache) in model.layers.iter().zip(self.layers.iter_mut()) {
            let (keys, values) = layer.attention.project_context(fused_context, base)?;
            let _ = cache.update_and_fetch(&keys, &values)?;
        }
        self.logical_len = self.logical_len.saturating_add(rows);
        Ok(())
    }

    pub(crate) fn logical_len(&self) -> i32 {
        self.logical_len
    }

    pub(crate) fn eval(&self) -> Result<()> {
        let mut arrays = Vec::new();
        for cache in &self.layers {
            cache.collect_cache_arrays(&mut arrays);
        }
        if arrays.is_empty() {
            Ok(())
        } else {
            MxArray::eval_arrays(&arrays)
        }
    }
}

fn lm_head_has_bias(lm_head: Option<&LinearProj>) -> bool {
    match lm_head {
        Some(LinearProj::Standard(lin)) => lin.bias_ref().is_some(),
        Some(LinearProj::Quantized(ql)) => ql.get_bias().is_some(),
        Some(LinearProj::SplashTiled64Q8(sq8)) => sq8.bias().is_some(),
        None => false,
    }
}

fn softcap_2d(logits_2d: &MxArray, vocab: usize, cap: f32) -> Result<MxArray> {
    if (crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available())
        && matches!(logits_2d.dtype()?, DType::BFloat16 | DType::Float32)
        && let Ok(capped) = crate::models::inkling2::kernels::inkling2_lm_head_softcap(
            logits_2d, None, vocab, cap, false,
        )
    {
        return Ok(capped);
    }
    let cap_f64 = cap as f64;
    logits_2d.div_scalar(cap_f64)?.tanh()?.mul_scalar(cap_f64)
}

pub(crate) struct DFlashModel {
    pub(crate) config: MuseGlimmerDFlashConfig,
    fc: LinearProj,
    hidden_norm: RMSNorm,
    layers: Vec<DFlashLayer>,
    norm: RMSNorm,
}

impl DFlashModel {
    /// Release any cached CUDA dense-prefill copies held by the legacy DFlash projections.
    pub(crate) fn clear_cuda_dense_prefill(&self) {
        self.fc.clear_cuda_dense_prefill();
        for layer in &self.layers {
            layer.attention.q_proj.clear_cuda_dense_prefill();
            layer.attention.k_proj.clear_cuda_dense_prefill();
            layer.attention.v_proj.clear_cuda_dense_prefill();
            layer.attention.o_proj.clear_cuda_dense_prefill();
            layer.mlp.clear_cuda_dense_prefill();
        }
    }

    pub(crate) fn from_loaded(
        config: MuseGlimmerDFlashConfig,
        fc: LinearProj,
        hidden_norm: RMSNorm,
        layers: Vec<DFlashLayer>,
        norm: RMSNorm,
    ) -> Self {
        Self {
            config,
            fc,
            hidden_norm,
            layers,
            norm,
        }
    }

    pub(crate) fn fuse_context(&self, taps: &[MxArray]) -> Result<MxArray> {
        if taps.len() != self.config.target_layers.len() || taps.is_empty() {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer DFlash expects {} target taps, got {}",
                self.config.target_layers.len(),
                taps.len()
            )));
        }
        let refs = taps.iter().collect::<Vec<_>>();
        let concatenated = MxArray::concatenate_many(refs, Some(2))?;
        self.hidden_norm.forward(&self.fc.forward(&concatenated)?)
    }

    fn forward_block_hidden(
        &self,
        target_embedding: &Embedding,
        block_ids: &MxArray,
        query_base: i32,
        context: &DFlashContextCache,
    ) -> Result<MxArray> {
        let mut hidden = target_embedding.forward(block_ids)?;
        let context_len = context.logical_len;
        for (index, layer) in self.layers.iter().enumerate() {
            let cached = context.layers[index].get_cached_kv();
            let live_len = cached
                .as_ref()
                .map(|(keys, _)| keys.shape_at(2))
                .transpose()?
                .unwrap_or(0) as i32;
            let context_base = context_len.saturating_sub(live_len);
            hidden = layer.forward(&hidden, cached.as_ref(), context_base, query_base)?;
        }
        self.norm.forward(&hidden)
    }

    /// Project `[1, K, H]` normed hidden rows through the target `lm_head`,
    /// pre-multiplying by `output_multiplier` on `[1, K, H]` (30x smaller than
    /// `[1, K, vocab]`) whenever the head is bias-free.
    fn project_scaled_raw_logits(
        hidden: &MxArray,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        target_config: &MuseGlimmerTextConfig,
    ) -> Result<MxArray> {
        let mult = target_config.output_multiplier as f64;
        let apply_mult = (target_config.output_multiplier - 1.0).abs() > f32::EPSILON;
        if apply_mult && !lm_head_has_bias(target_lm_head) {
            let scaled = hidden.mul_scalar(mult)?;
            crate::models::forward::project_logits(&scaled, target_lm_head, target_embedding)
        } else {
            let raw =
                crate::models::forward::project_logits(hidden, target_lm_head, target_embedding)?;
            if apply_mult {
                raw.mul_scalar(mult)
            } else {
                Ok(raw)
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn forward_block(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        target_config: &MuseGlimmerTextConfig,
        block_ids: &MxArray,
        query_base: i32,
        context: &DFlashContextCache,
    ) -> Result<MxArray> {
        let hidden = self.forward_block_hidden(target_embedding, block_ids, query_base, context)?;
        let rows = hidden.shape_at(1)?;
        let vocab = target_config.vocab_size as i64;
        let raw_logits = Self::project_scaled_raw_logits(
            &hidden,
            target_embedding,
            target_lm_head,
            target_config,
        )?;
        let logits_2d = raw_logits.reshape(&[rows, vocab])?;
        let capped = softcap_2d(
            &logits_2d,
            target_config.vocab_size,
            target_config.final_logit_softcapping,
        )?;
        capped.reshape(&[1, rows, vocab])
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose<R: Rng + ?Sized>(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        target_config: &MuseGlimmerTextConfig,
        context: &DFlashContextCache,
        anchor: u32,
        max_len: usize,
        sampling: &SamplingConfig,
        rng: &mut R,
    ) -> Result<(Vec<i32>, Vec<MxArray>)> {
        if max_len == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        // DFlash is parallel infill, not an autoregressive draft. The query
        // contains one bonus/anchor token followed by K mask tokens, and only
        // the K mask rows are projected to draft distributions. Slice off
        // anchor row 0 BEFORE `lm_head` to save 1/(K+1) of the vocab matmul.
        let ids = parallel_query_ids(anchor, self.config.mask_token_id, max_len);
        let block = MxArray::from_int32(&ids, &[1, ids.len() as i64])?;
        let hidden =
            self.forward_block_hidden(target_embedding, &block, context.logical_len, context)?;
        let proposal_hidden = hidden.slice_axis(1, 1, max_len as i64 + 1)?;
        let raw_logits = Self::project_scaled_raw_logits(
            &proposal_hidden,
            target_embedding,
            target_lm_head,
            target_config,
        )?;
        let vocab = target_config.vocab_size as i64;
        let logits_2d = raw_logits.reshape(&[max_len as i64, vocab])?;
        let cap = target_config.final_logit_softcapping;
        let greedy = is_greedy_temperature(sampling.temperature.unwrap_or(1.0));

        if greedy {
            // R5: fused softcap + argmax in one Metal/CUDA kernel (zero [K, V]
            // capped logits DRAM write and zero K-iteration slice+argmax loop!).
            if (crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available())
                && matches!(logits_2d.dtype()?, DType::BFloat16 | DType::Float32)
                && let Ok(argmax_ids) =
                    crate::models::inkling2::kernels::inkling2_lm_head_softcap_argmax(
                        &logits_2d,
                        None,
                        target_config.vocab_size,
                        cap,
                        false,
                    )
            {
                return Ok((argmax_ids.to_int32()?.to_vec(), Vec::new()));
            }
            let capped = softcap_2d(&logits_2d, target_config.vocab_size, cap)?;
            let argmax_ids = capped.argmax(1, Some(false))?.astype(DType::Int32)?;
            return Ok((argmax_ids.to_int32()?.to_vec(), Vec::new()));
        }

        let capped = softcap_2d(&logits_2d, target_config.vocab_size, cap)?;
        let mut draft_ids = Vec::with_capacity(max_len);
        let mut distributions = Vec::with_capacity(max_len);
        for position in 0..max_len {
            let row = capped
                .slice_axis(0, position as i64, position as i64 + 1)?
                .reshape(&[vocab])?;
            let distribution =
                sampling_distribution(&row, Some(*sampling))?.astype(DType::Float32)?;
            draft_ids.push(crate::sampling::sample_dense_distribution_array(
                &distribution,
                rng,
            )?);
            distributions.push(distribution);
        }
        Ok((
            crate::sampling::materialize_draft_tokens(&draft_ids)?,
            distributions,
        ))
    }
}
