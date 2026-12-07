//! Multi-Token Prediction (MTP) head for Qwen3.5 dense.
//!
//! Mirrors the MTPLX `_MTPModule` (`MTPLX/mtplx/mtp_patch.py:362-369`):
//!
//! ```text
//! pre_fc_norm_hidden     : RMSNorm(hidden_size)
//! pre_fc_norm_embedding  : RMSNorm(hidden_size)
//! fc                     : Linear(2*hidden, hidden, bias=False)
//! layers                 : [DecoderLayer × n_mtp_layers]
//! norm                   : RMSNorm(hidden_size)
//! ```
//!
//! The MTP `DecoderLayer`s are pinned to `layer_idx = full_attention_interval - 1`,
//! which selects a full-attention layer (NOT GDN linear-attention). This
//! module enforces that invariant at construction and rejects configs that
//! would silently produce GDN-typed MTP layers.
//!
//! `forward()` runs one MTP draft step:
//!
//! ```text
//! h_norm = pre_fc_norm_hidden(prev_hidden)
//! e_norm = pre_fc_norm_embedding(prev_emb)
//! h = fc(concat([e_norm, h_norm], axis=-1))
//! for layer in layers: h = layer(h, mask=None, cache=...)
//! return norm(h)
//! ```
//!
//! Callers apply `lm_head` to the returned hidden state to obtain draft
//! logits. The `mtp.*` weights are loaded as plain Rust tensors and used
//! directly by this eager forward.
//!
//! Weight loading mirrors the per-layer attn/mlp/norm flow in
//! `persistence::apply_weights_inner`: MTP layers are full-attention only,
//! so the GDN branch is unreachable but kept as a defensive `Err` return
//! for catastrophic config mismatches caught at load time rather than at
//! decode time.

use std::collections::HashMap;

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};
use crate::models::mtp_drafter::DrafterBodyVariant;
use crate::models::quant_dispatch::{
    QslBuildSpec, QslFp8Policy, QslSym8Policy, build_qsl, effective_plq_for,
};
use crate::moe::SwitchGLU;
use crate::nn::{Linear, RMSNorm};

use super::config::{Qwen3_5Config, Qwen35MoeParams};
use super::decoder_layer::{AttentionType, DecoderLayer, MLPType};
use super::layer_cache::Qwen3_5LayerCache;
use crate::models::quantized_linear::{
    LinearProj, MLPVariant, PerLayerMode, PerLayerQuant, QuantizedLinear, QuantizedSwitchLinear,
    is_quantized_checkpoint, release_tiled_kquant_sources, try_build_affine_quantized_linear_tiled,
    try_build_kquant_quantized_linear_tiled, try_build_mxfp4_quantized_linear,
    try_build_mxfp8_quantized_linear, try_build_nvfp4_quantized_linear,
};

/// Reject unsupported plain-E4M3 state before any MTP dense setter can see raw
/// Uint8 weight bytes. A body-level plain-FP8 default may legitimately coexist
/// with a BF16 MTP head, so only explicit `mtp.*` overrides and actual Uint8
/// MTP storage are rejected. Uint8 alone is not a plain-FP8 discriminator:
/// valid MXFP8 uses Uint8 weights plus Uint8 E8M0 scales. Accept that pair only
/// when the projection's effective mode resolves to MXFP8; plain FP8's floating
/// per-output scales and every mode/storage mismatch remain fail-closed.
pub(crate) fn reject_unsupported_fp8_mtp_state(
    params: &HashMap<String, MxArray>,
    default_plq: PerLayerQuant,
    default_gate_plq: Option<PerLayerQuant>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    loader: &str,
) -> Result<()> {
    if let Some((prefix, _)) = per_layer_quant
        .iter()
        .find(|(prefix, plq)| prefix.starts_with("mtp.") && plq.mode == PerLayerMode::Fp8E4m3)
    {
        return Err(Error::from_reason(format!(
            "{loader}: unsupported explicit fp8_e4m3 metadata for MTP projection '{prefix}'; \
             official recipes keep all mtp.* tensors BF16"
        )));
    }
    for (key, weight) in params
        .iter()
        .filter(|(key, _)| key.starts_with("mtp.") && key.ends_with(".weight"))
    {
        if weight.dtype()? != DType::Uint8 {
            continue;
        }

        let prefix = key
            .strip_suffix(".weight")
            .ok_or_else(|| Error::from_reason("MTP weight key lost its suffix"))?;
        let mode = crate::models::quant_dispatch::effective_plq_for(
            prefix,
            per_layer_quant,
            default_plq,
            default_gate_plq,
        )
        .mode;
        let scales_key = format!("{prefix}.scales");
        let Some(scales) = params.get(&scales_key) else {
            return Err(Error::from_reason(format!(
                "{loader}: unsupported Uint8 MTP storage at '{key}' has no mandatory \
                 '{scales_key}' sidecar; refusing before the dense fallback can install raw \
                 bytes as a Linear weight"
            )));
        };
        let scales_dtype = scales.dtype()?;

        if mode == PerLayerMode::Mxfp8 && scales_dtype == DType::Uint8 {
            continue;
        }

        if matches!(
            scales_dtype,
            DType::Float32 | DType::Float16 | DType::BFloat16
        ) {
            return Err(Error::from_reason(format!(
                "{loader}: unsupported plain FP8 Uint8 MTP storage at '{key}' has floating \
                 scales ({scales_dtype:?}) while its quant mode resolves to {mode:?}; refusing \
                 before the dense fallback can install raw E4M3 bytes as a Linear weight"
            )));
        }

        return Err(Error::from_reason(format!(
            "{loader}: Uint8 MXFP8 MTP storage at '{key}' has {scales_dtype:?} scales but its \
             quant mode resolves to {mode:?}; only resolved Mxfp8 with Uint8 scales is \
             supported, refusing before mutation"
        )));
    }
    Ok(())
}

/// Multi-Token Prediction head for Qwen3.5 dense.
///
/// One instance is owned by `Qwen35Inner` when
/// `config.n_mtp_layers > 0`. The decode loop is the only intended caller
/// of [`forward`](Self::forward). See module docs for the architecture.
pub struct Qwen3_5MTPModule {
    is_moe: bool,
    pre_fc_norm_hidden: RMSNorm,
    pre_fc_norm_embedding: RMSNorm,
    #[cfg(not(feature = "test-hooks"))]
    fc: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fc: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    layers: Vec<DecoderLayer>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub layers: Vec<DecoderLayer>,
    norm: RMSNorm,
}

impl Qwen3_5MTPModule {
    /// Construct a dense MTP module sized from `config`.
    ///
    /// MTP layers are pinned to `fa_idx = max(full_attention_interval - 1,
    /// 0)`. We assert `config.is_linear_layer(fa_idx) == false` so a
    /// misconfigured checkpoint (e.g. `full_attention_interval <= 0` where
    /// every layer would be GDN) is rejected at load time with a
    /// descriptive error rather than silently constructing linear-attention
    /// MTP layers — the speculative-decode flow downstream assumes
    /// full-attention KV caches per draft step.
    pub fn new(config: &Qwen3_5Config) -> Result<Self> {
        Self::new_with_moe(config, None)
    }

    /// Construct a dense or MoE MTP module sized from `config` and optional
    /// [`Qwen35MoeParams`].
    ///
    /// When `moe` is `Some`, each MTP layer's MLP flavor (`MLPType::MoE` vs
    /// `MLPType::Dense`) follows `moe.is_moe_layer(fa_idx)`, mirroring the
    /// main decoder at `fa_idx`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new_with_moe(
        config: &Qwen3_5Config,
        moe: Option<&Qwen35MoeParams>,
    ) -> Result<Self> {
        Self::new_with_moe_inner(config, moe)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new_with_moe(config: &Qwen3_5Config, moe: Option<&Qwen35MoeParams>) -> Result<Self> {
        Self::new_with_moe_inner(config, moe)
    }

    fn new_with_moe_inner(config: &Qwen3_5Config, moe: Option<&Qwen35MoeParams>) -> Result<Self> {
        let n_layers = config.n_mtp_layers;
        if n_layers <= 0 {
            return Err(Error::from_reason(format!(
                "Qwen3_5MTPModule::new: config.n_mtp_layers must be > 0 (got {n_layers})"
            )));
        }

        let fa_idx = Self::mtp_fa_idx(config);
        if config.is_linear_layer(fa_idx) {
            return Err(Error::from_reason(format!(
                "Qwen3_5MTPModule::new: refusing to build GDN (linear-attention) MTP layers. \
                 fa_idx={fa_idx} would resolve to a linear layer under \
                 full_attention_interval={}",
                config.full_attention_interval
            )));
        }

        let hidden = config.hidden_size as u32;
        let pre_fc_norm_hidden = RMSNorm::new(hidden, Some(config.rms_norm_eps))?;
        let pre_fc_norm_embedding = RMSNorm::new(hidden, Some(config.rms_norm_eps))?;
        // bias=false — MTPLX `_MTPModule.fc = nn.Linear(hidden*2, hidden,
        // bias=False)`. A bf16 fc is a `LinearProj::Standard`; the loader
        // swaps it to `Quantized` if the checkpoint ships a quantized fc.
        let fc = LinearProj::Standard(Linear::new(hidden * 2, hidden, Some(false))?);
        let layers = (0..n_layers as usize)
            .map(|_| DecoderLayer::new_with_moe(config, moe, fa_idx))
            .collect::<Result<Vec<_>>>()?;
        let norm = RMSNorm::new(hidden, Some(config.rms_norm_eps))?;

        Ok(Self {
            is_moe: moe.is_some(),
            pre_fc_norm_hidden,
            pre_fc_norm_embedding,
            fc,
            layers,
            norm,
        })
    }

    /// The full-attention layer index the MTP `DecoderLayer`s are pinned to.
    fn mtp_fa_idx(config: &Qwen3_5Config) -> usize {
        (config.full_attention_interval - 1).max(0) as usize
    }

    /// The MLP flavor (`Dense` vs `Moe`) of the MTP layer(s) for `(base, moe)`,
    /// matching `new_with_moe`.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn mtp_mlp_variant(
        base: &Qwen3_5Config,
        moe: Option<&Qwen35MoeParams>,
    ) -> DrafterBodyVariant {
        Self::mtp_mlp_variant_inner(base, moe)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn mtp_mlp_variant(
        base: &Qwen3_5Config,
        moe: Option<&Qwen35MoeParams>,
    ) -> DrafterBodyVariant {
        Self::mtp_mlp_variant_inner(base, moe)
    }

    fn mtp_mlp_variant_inner(
        base: &Qwen3_5Config,
        moe: Option<&Qwen35MoeParams>,
    ) -> DrafterBodyVariant {
        let fa_idx = Self::mtp_fa_idx(base);
        if moe.is_some_and(|m| m.is_moe_layer(fa_idx)) {
            DrafterBodyVariant::Moe
        } else {
            DrafterBodyVariant::Dense
        }
    }

    /// Number of MTP DecoderLayers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Build a fresh per-layer cache slot for every MTP layer.
    ///
    /// MTP layers are full-attention only (enforced in [`new`](Self::new)),
    /// so every slot is `Qwen3_5LayerCache::FullAttention`. Decode loops
    /// own these caches alongside the main per-layer caches and snapshot
    /// / restore them in lockstep when a verify-reject rolls back the
    /// draft prefix.
    pub fn fresh_caches(config: &Qwen3_5Config) -> Vec<Qwen3_5LayerCache> {
        (0..config.n_mtp_layers.max(0) as usize)
            .map(|_| Qwen3_5LayerCache::new_full_attention())
            .collect()
    }

    /// One MTP draft step.
    ///
    /// Inputs are `[B, T, hidden]`. The decode loop typically calls this
    /// with `T = 1` (single committed-position draft) but the
    /// implementation handles arbitrary `T` for parity with the main
    /// decoder; the caller applies `lm_head` to the returned hidden state.
    ///
    /// `caches` is a slice of one cache per MTP layer (use
    /// [`fresh_caches`](Self::fresh_caches) on first call). Passing `None`
    /// is supported but means K/V are recomputed every step — only
    /// useful for shape/sanity tests.
    pub fn forward(
        &mut self,
        prev_hidden: &MxArray,
        prev_emb: &MxArray,
        caches: Option<&mut [Qwen3_5LayerCache]>,
    ) -> Result<MxArray> {
        let h_norm = self.pre_fc_norm_hidden.forward(prev_hidden)?;
        let e_norm = self.pre_fc_norm_embedding.forward(prev_emb)?;
        // Concat along the hidden axis (last dim) and project back to
        // hidden via the bias-free fc. The order is `[embedding, hidden]`
        // — MTPLX's `MTPContract.concat_order` default `"embedding_hidden"`
        // (`MTPLX/mtplx/mtp_patch.py`). The bias-free `fc` weight columns
        // `[0:hidden]` consume the embedding half and `[hidden:2*hidden]`
        // the hidden half; a swapped order silently corrupts the
        // projection. Logged once so a `MLX_NODE_LOG=debug` run records
        // the contract this build shipped.
        {
            static CONCAT_ORDER_LOGGED: std::sync::Once = std::sync::Once::new();
            CONCAT_ORDER_LOGGED.call_once(|| {
                tracing::debug!(
                    target: "mlx_core::mtp",
                    concat_order = "[embedding, hidden]",
                    n_layers = self.layers.len(),
                    "MTP fc concat order (Rust eager forward)"
                );
            });
        }
        let concat = MxArray::concatenate(&e_norm, &h_norm, -1)?;
        let mut h = self.fc.forward(&concat)?;

        match caches {
            Some(cs) => {
                if cs.len() != self.layers.len() {
                    return Err(Error::from_reason(format!(
                        "Qwen3_5MTPModule::forward: caches length {} != layers length {}",
                        cs.len(),
                        self.layers.len()
                    )));
                }
                for (layer, cache) in self.layers.iter_mut().zip(cs.iter_mut()) {
                    // MTP layers are full-attention; mask=None matches
                    // MTPLX which passes no explicit mask for single-step
                    // draft updates (the cache offset provides causality).
                    h = layer.forward(&h, None, Some(cache), None, false)?;
                }
            }
            None => {
                for layer in self.layers.iter_mut() {
                    h = layer.forward(&h, None, None, None, false)?;
                }
            }
        }

        self.norm.forward(&h)
    }

    /// Load MTP weights from `params` under the `mtp.` prefix.
    ///
    /// Supports both dense and quantized checkpoints. Mirrors the
    /// per-layer flow in `persistence::apply_weights_inner` for the
    /// `AttentionType::Full` and `MLPVariant::Standard` branches, since
    /// MTP layers are full-attention only.
    ///
    /// Quantization-resolution closure inlines the same logic as
    /// `apply_weights_inner::try_build_ql`, intentionally duplicated to
    /// keep the MTP scope surgical rather than refactoring the dense
    /// persistence loader.
    ///
    /// Keys consumed:
    ///   - `mtp.fc.weight` (+ `.scales` / `.biases` if affine-quantized)
    ///   - `mtp.norm.weight`
    ///   - `mtp.pre_fc_norm_hidden.weight`
    ///   - `mtp.pre_fc_norm_embedding.weight`
    ///   - `mtp.layers.{i}.<suffix>` for every standard per-layer key
    ///     understood by the main decoder loop.
    ///
    /// `params` is `&mut` for the same reason as the dense loader's: a K-quant
    /// or bf16-companion affine projection repacked into the Tiled64 layout
    /// has its row-major source arrays released from the map once its owner
    /// is installed (`release_tiled_kquant_sources`).
    pub fn apply_weights(
        &mut self,
        params: &mut HashMap<String, MxArray>,
        default_plq: PerLayerQuant,
        default_gate_plq: Option<PerLayerQuant>,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        compute_dtype: DType,
    ) -> Result<()> {
        reject_unsupported_fp8_mtp_state(
            params,
            default_plq,
            default_gate_plq,
            per_layer_quant,
            "Qwen3_5MTPModule::apply_weights",
        )?;
        let is_quantized = is_quantized_checkpoint(params);
        // For the completion trace below: judged on the checkpoint, before
        // a tiled `mtp.fc` releases its sidecars from the map.
        let fc_quant = if params.contains_key("mtp.fc.scales") {
            "quantized"
        } else if params.contains_key("mtp.fc.weight") {
            "dense"
        } else {
            "MISSING"
        };
        let tiled_prefixes = std::cell::RefCell::new(Vec::<String>::new());

        let plq_for = |prefix: &str| -> PerLayerQuant {
            effective_plq_for(prefix, per_layer_quant, default_plq, default_gate_plq)
        };
        let try_build_ql =
            |params: &HashMap<String, MxArray>, prefix: &str| -> Result<Option<QuantizedLinear>> {
                let plq = plq_for(prefix);
                Ok(match plq.mode {
                    PerLayerMode::Mxfp4 => try_build_mxfp4_quantized_linear(params, prefix),
                    PerLayerMode::Mxfp8 => try_build_mxfp8_quantized_linear(params, prefix),
                    PerLayerMode::Nvfp4 => try_build_nvfp4_quantized_linear(params, prefix),
                    // The upfront state guard rejects explicit metadata / Uint8
                    // storage. A body-level FP8 default with BF16 MTP weights may
                    // still resolve here and correctly takes the dense fallback.
                    PerLayerMode::Fp8E4m3 => None,
                    // Tiled64 into the affine K-quant contract as in the dense
                    // loader's `try_build_ql` (no activation-fp8 site is ever
                    // an `mtp.*` prefix, so no calibrated amax to honour).
                    PerLayerMode::Affine => try_build_affine_quantized_linear_tiled(
                        params,
                        prefix,
                        plq.group_size,
                        plq.bits,
                        &mut tiled_prefixes.borrow_mut(),
                    )?,
                    // Unreachable in practice: `apply_weights_inner` skips the MTP
                    // load entirely for sym8 checkpoints (the loader disables
                    // speculative MTP under sym8). `None` here keeps the
                    // exhaustive match honest without silently mis-packing.
                    PerLayerMode::Sym8 => None,
                    // Direct Qwen3.8 GGUFs may carry a packed inline MTP head;
                    // build each projection with its exact source mode.
                    PerLayerMode::Q6K
                    | PerLayerMode::Q4K
                    | PerLayerMode::Q5K
                    | PerLayerMode::Q3K
                    | PerLayerMode::Q2K
                    | PerLayerMode::IQ4NL
                    | PerLayerMode::IQ4XS
                    | PerLayerMode::IQ3S
                    | PerLayerMode::IQ2XXS
                    | PerLayerMode::IQ2XS
                    | PerLayerMode::IQ2S
                    | PerLayerMode::IQ3XXS
                    | PerLayerMode::IQ1S
                    | PerLayerMode::IQ1M => {
                        // Tiled64 repack as in the dense loader's `try_build_ql`,
                        // recording the prefix for the post-install release.
                        try_build_kquant_quantized_linear_tiled(
                            params,
                            prefix,
                            plq.mode,
                            plq.layout,
                            "qwen3_5_mtp",
                            &mut tiled_prefixes.borrow_mut(),
                        )?
                    }
                })
            };
        let try_build_qsl = |params: &HashMap<String, MxArray>,
                             prefix: &str|
         -> Result<Option<QuantizedSwitchLinear>> {
            let plq = plq_for(prefix);
            build_qsl(
                params,
                prefix,
                plq,
                QslBuildSpec {
                    family: "qwen3_5_mtp",
                    validate_storage: false,
                    fp8: QslFp8Policy::ReturnNone,
                    sym8: QslSym8Policy::RejectExplicitOrScaled(per_layer_quant),
                    nvfp4_only: false,
                    affine_optional_outer_scale: false,
                    nvfp4_outer_scale: None,
                },
            )
        };

        // Top-level normalizations.
        if let Some(w) = params.get("mtp.pre_fc_norm_hidden.weight") {
            self.pre_fc_norm_hidden.set_weight(w)?;
        }
        if let Some(w) = params.get("mtp.pre_fc_norm_embedding.weight") {
            self.pre_fc_norm_embedding.set_weight(w)?;
        }
        if let Some(w) = params.get("mtp.norm.weight") {
            self.norm.set_weight(w)?;
        }

        // fc projection. Installs through the same mode-aware `try_build_ql`
        // dispatch as the attention/MLP projections below, so a quantized fc
        // honors its per-layer mode (including native K/IQ modes) instead of
        // being forced through affine-only dequant. A bf16 fc (no `.scales`)
        // stays a `LinearProj::Standard` and uses the dense matmul as before.
        if let Some(ql) = try_build_ql(params, "mtp.fc")? {
            self.fc.set_quantized(ql);
            release_tiled_kquant_sources(params, &mut tiled_prefixes.borrow_mut());
        } else if let Some(w) = params.get("mtp.fc.weight") {
            self.fc.set_weight(w, "mtp.fc")?;
        }

        // Per-MTP-layer weights. The body below is a focused copy of
        // the AttentionType::Full + MLPVariant::Standard branches in
        // `apply_weights_inner` (persistence.rs:421-526), specialised
        // for the `mtp.layers.{i}.` prefix. MTP layers are
        // full-attention only (enforced in `new`), so the GDN /
        // `linear_attn.*` branch is intentionally omitted; if the
        // checkpoint disagrees with that invariant the per-layer set_*
        // calls below leave the GDN operator with random-init weights —
        // a divergence that would surface at first decode rather than
        // silently. We guard explicitly to fail loud.
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let prefix = format!("mtp.layers.{}", i);

            let attn = match &mut layer.attn {
                AttentionType::Full(a) => a,
                AttentionType::Linear(_) => {
                    return Err(Error::from_reason(format!(
                        "Qwen3_5MTPModule::apply_weights: MTP layer {i} unexpectedly Linear; \
                         this indicates a config/architecture mismatch — MTP layers must be \
                         full-attention (see Qwen3_5MTPModule::new)"
                    )));
                }
            };

            if is_quantized {
                if let Some(ql) = try_build_ql(params, &format!("{}.self_attn.q_proj", prefix))? {
                    attn.set_quantized_q_proj(ql);
                } else if let Some(w) = params.get(&format!("{}.self_attn.q_proj.weight", prefix)) {
                    attn.set_q_proj_weight(w)?;
                }
                if let Some(ql) = try_build_ql(params, &format!("{}.self_attn.k_proj", prefix))? {
                    attn.set_quantized_k_proj(ql);
                } else if let Some(w) = params.get(&format!("{}.self_attn.k_proj.weight", prefix)) {
                    attn.set_k_proj_weight(w)?;
                }
                if let Some(ql) = try_build_ql(params, &format!("{}.self_attn.v_proj", prefix))? {
                    attn.set_quantized_v_proj(ql);
                } else if let Some(w) = params.get(&format!("{}.self_attn.v_proj.weight", prefix)) {
                    attn.set_v_proj_weight(w)?;
                }
                if let Some(ql) = try_build_ql(params, &format!("{}.self_attn.o_proj", prefix))? {
                    attn.set_quantized_o_proj(ql);
                } else if let Some(w) = params.get(&format!("{}.self_attn.o_proj.weight", prefix)) {
                    attn.set_o_proj_weight(w)?;
                }
            } else {
                if let Some(w) = params.get(&format!("{}.self_attn.q_proj.weight", prefix)) {
                    attn.set_q_proj_weight(w)?;
                }
                if let Some(w) = params.get(&format!("{}.self_attn.k_proj.weight", prefix)) {
                    attn.set_k_proj_weight(w)?;
                }
                if let Some(w) = params.get(&format!("{}.self_attn.v_proj.weight", prefix)) {
                    attn.set_v_proj_weight(w)?;
                }
                if let Some(w) = params.get(&format!("{}.self_attn.o_proj.weight", prefix)) {
                    attn.set_o_proj_weight(w)?;
                }
            }
            if let Some(w) = params.get(&format!("{}.self_attn.q_norm.weight", prefix)) {
                attn.set_q_norm_weight(w, compute_dtype)?;
            }
            if let Some(w) = params.get(&format!("{}.self_attn.k_norm.weight", prefix)) {
                attn.set_k_norm_weight(w, compute_dtype)?;
            }
            if let Some(w) = params.get(&format!("{}.self_attn.q_proj.bias", prefix)) {
                attn.set_q_proj_bias(Some(w))?;
            }
            if let Some(w) = params.get(&format!("{}.self_attn.k_proj.bias", prefix)) {
                attn.set_k_proj_bias(Some(w))?;
            }
            if let Some(w) = params.get(&format!("{}.self_attn.v_proj.bias", prefix)) {
                attn.set_v_proj_bias(Some(w))?;
            }
            if let Some(w) = params.get(&format!("{}.self_attn.o_proj.bias", prefix)) {
                attn.set_o_proj_bias(Some(w))?;
            }
            // Finalize the block-ordered q/gate split once: dense projections
            // cache a transpose, while affine and native K/IQ projections
            // reorder their packed row-coupled operands without dequantizing.
            attn.finalize_q_gate_block()?;
            attn.finalize_kv_proj()?;

            // MLP — dense MLP, MoE switch_mlp + router gate + shared_expert, or
            // already-quantized (no-op).
            match &mut layer.mlp {
                MLPType::Dense(MLPVariant::Standard(mlp)) => {
                    if is_quantized {
                        let gate_key = format!("{}.mlp.gate_proj", prefix);
                        let up_key = format!("{}.mlp.up_proj", prefix);
                        let down_key = format!("{}.mlp.down_proj", prefix);
                        let q_gate = try_build_ql(params, &gate_key)?;
                        let q_up = try_build_ql(params, &up_key)?;
                        let q_down = try_build_ql(params, &down_key)?;
                        if let (Some(qg), Some(qu), Some(qd)) = (q_gate, q_up, q_down) {
                            layer.set_quantized_dense_mlp(qg, qu, qd)?;
                        } else {
                            if let Some(w) = params.get(&format!("{}.weight", gate_key)) {
                                mlp.set_gate_proj_weight(w)?;
                            }
                            if let Some(w) = params.get(&format!("{}.weight", up_key)) {
                                mlp.set_up_proj_weight(w)?;
                            }
                            if let Some(w) = params.get(&format!("{}.weight", down_key)) {
                                mlp.set_down_proj_weight(w)?;
                            }
                        }
                    } else {
                        if let Some(w) = params.get(&format!("{}.mlp.gate_proj.weight", prefix)) {
                            mlp.set_gate_proj_weight(w)?;
                        }
                        if let Some(w) = params.get(&format!("{}.mlp.up_proj.weight", prefix)) {
                            mlp.set_up_proj_weight(w)?;
                        }
                        if let Some(w) = params.get(&format!("{}.mlp.down_proj.weight", prefix)) {
                            mlp.set_down_proj_weight(w)?;
                        }
                    }
                }
                MLPType::Dense(MLPVariant::Quantized { .. }) => {
                    // Already swapped on a prior call — no-op.
                }
                MLPType::MoE(moe) => {
                    if is_quantized {
                        if let Some(ql) = try_build_ql(params, &format!("{}.mlp.gate", prefix))? {
                            moe.set_quantized_gate(ql);
                        } else if let Some(w) = params.get(&format!("{}.mlp.gate.weight", prefix)) {
                            moe.set_gate_weight(w)?;
                        }

                        let gate_proj_key = format!("{}.mlp.switch_mlp.gate_proj", prefix);
                        let up_proj_key = format!("{}.mlp.switch_mlp.up_proj", prefix);
                        let down_proj_key = format!("{}.mlp.switch_mlp.down_proj", prefix);

                        let q_gate = try_build_qsl(params, &gate_proj_key)?;
                        let q_up = try_build_qsl(params, &up_proj_key)?;
                        let q_down = try_build_qsl(params, &down_proj_key)?;

                        if let (Some(qg), Some(qu), Some(qd)) = (q_gate, q_up, q_down) {
                            let quantized_switch = SwitchGLU::new_quantized(qg, qu, qd);
                            moe.set_switch_mlp(quantized_switch);
                        } else {
                            if let Some(w) = params.get(&format!("{}.weight", gate_proj_key)) {
                                moe.set_switch_mlp_gate_proj_weight(w);
                            }
                            if let Some(w) = params.get(&format!("{}.weight", up_proj_key)) {
                                moe.set_switch_mlp_up_proj_weight(w);
                            }
                            if let Some(w) = params.get(&format!("{}.weight", down_proj_key)) {
                                moe.set_switch_mlp_down_proj_weight(w);
                            }
                        }

                        let se_gate_key = format!("{}.mlp.shared_expert.gate_proj", prefix);
                        let se_up_key = format!("{}.mlp.shared_expert.up_proj", prefix);
                        let se_down_key = format!("{}.mlp.shared_expert.down_proj", prefix);

                        let q_se_gate = try_build_ql(params, &se_gate_key)?;
                        let q_se_up = try_build_ql(params, &se_up_key)?;
                        let q_se_down = try_build_ql(params, &se_down_key)?;

                        if let (Some(qg), Some(qu), Some(qd)) = (q_se_gate, q_se_up, q_se_down) {
                            moe.set_quantized_shared_expert(qg, qu, qd)?;
                        } else {
                            if let Some(w) = params.get(&format!("{}.weight", se_gate_key)) {
                                moe.set_shared_expert_gate_proj_weight(w)?;
                            }
                            if let Some(w) = params.get(&format!("{}.weight", se_up_key)) {
                                moe.set_shared_expert_up_proj_weight(w)?;
                            }
                            if let Some(w) = params.get(&format!("{}.weight", se_down_key)) {
                                moe.set_shared_expert_down_proj_weight(w)?;
                            }
                        }

                        if let Some(ql) =
                            try_build_ql(params, &format!("{}.mlp.shared_expert_gate", prefix))?
                        {
                            moe.set_quantized_shared_expert_gate(ql);
                        } else if let Some(w) =
                            params.get(&format!("{}.mlp.shared_expert_gate.weight", prefix))
                        {
                            moe.set_shared_expert_gate_weight(w)?;
                        }
                        moe.finalize_grouped_layout()?;
                    } else {
                        if let Some(w) = params.get(&format!("{}.mlp.gate.weight", prefix)) {
                            moe.set_gate_weight(w)?;
                        }
                        if let Some(w) =
                            params.get(&format!("{}.mlp.switch_mlp.gate_proj.weight", prefix))
                        {
                            moe.set_switch_mlp_gate_proj_weight(w);
                        }
                        if let Some(w) =
                            params.get(&format!("{}.mlp.switch_mlp.up_proj.weight", prefix))
                        {
                            moe.set_switch_mlp_up_proj_weight(w);
                        }
                        if let Some(w) =
                            params.get(&format!("{}.mlp.switch_mlp.down_proj.weight", prefix))
                        {
                            moe.set_switch_mlp_down_proj_weight(w);
                        }
                        if let Some(w) =
                            params.get(&format!("{}.mlp.shared_expert.gate_proj.weight", prefix))
                        {
                            moe.set_shared_expert_gate_proj_weight(w)?;
                        }
                        if let Some(w) =
                            params.get(&format!("{}.mlp.shared_expert.up_proj.weight", prefix))
                        {
                            moe.set_shared_expert_up_proj_weight(w)?;
                        }
                        if let Some(w) =
                            params.get(&format!("{}.mlp.shared_expert.down_proj.weight", prefix))
                        {
                            moe.set_shared_expert_down_proj_weight(w)?;
                        }
                        if let Some(w) =
                            params.get(&format!("{}.mlp.shared_expert_gate.weight", prefix))
                        {
                            moe.set_shared_expert_gate_weight(w)?;
                        }
                    }
                }
            }

            if self.is_moe {
                if let Some(w) = params.get(&format!("{}.input_layernorm.weight", prefix)) {
                    layer.set_input_layernorm_weight_raw(w)?;
                }
                if let Some(w) = params.get(&format!("{}.post_attention_layernorm.weight", prefix))
                {
                    layer.set_post_attention_layernorm_weight_raw(w)?;
                }
            } else {
                if let Some(w) = params.get(&format!("{}.input_layernorm.weight", prefix)) {
                    layer.set_input_layernorm_weight(w, compute_dtype)?;
                }
                if let Some(w) = params.get(&format!("{}.post_attention_layernorm.weight", prefix))
                {
                    layer.set_post_attention_layernorm_weight(w, compute_dtype)?;
                }
            }
            // The layer owns its tiled projections now; drop the map's
            // row-major originals (see the dense loader's layer loop).
            release_tiled_kquant_sources(params, &mut tiled_prefixes.borrow_mut());
        }

        tracing::debug!(
            target: "mlx_core::mtp",
            is_quantized,
            default_quant_mode = ?default_plq.mode,
            fc_load = fc_quant,
            n_layers = self.layers.len(),
            "MTP apply_weights complete"
        );

        Ok(())
    }

    /// Whether the MTP head holds ANY quantized linear (fc, attention
    /// projection, or MLP).
    ///
    /// The model-level `save_model_sync` path is dense/bf16-only: it
    /// serializes `Linear::get_weight()` (the dense `weight` slot only, NOT
    /// the packed quantized block) and NaN-validates every emitted tensor via
    /// `to_float32()`. For a quantized MTP head that dense slot is not a
    /// faithful bf16 representation of the quantized payload: per-layer
    /// `QuantizedLinear`s keep their packed uint32 in `weight` (emitting it as
    /// bf16 is outright garbage), and the top-level `fc` `nn::Linear`
    /// dequantizes on load (a lossy bf16 copy). Either way the head is not
    /// round-trippable, and emitting it would masquerade as a valid bf16 head
    /// on reload. `save_model_sync` calls this before any filesystem mutation
    /// and rejects the whole save when any sub-linear is quantized.
    ///
    /// `mtp_weights_loaded` alone does NOT distinguish quantized vs bf16, so
    /// this explicit quant check is required.
    pub fn has_quantized_weights(&self) -> bool {
        if self.fc.is_quantized() {
            return true;
        }
        self.layers.iter().any(|layer| {
            let attn_quantized = match &layer.attn {
                AttentionType::Full(a) => a.is_quantized(),
                // MTP layers are full-attention only (enforced in `new`);
                // treat an unexpected Linear conservatively as "quantized"
                // so the save path rejects rather than emits garbage.
                AttentionType::Linear(_) => true,
            };
            attn_quantized || layer.mlp.is_quantized()
        })
    }

    /// Serialize the MTP head's bf16 weights keyed with the on-disk `mtp.`
    /// prefix.
    ///
    /// Returns a SUPERSET of the keys the loader requires
    /// (`mtp_drafter::missing_required_mtp_keys`): every top-level norm + fc
    /// and, per MTP layer, the four attention projections, q/k/v norms, the
    /// three dense-MLP projections, and the two layer norms. Mirrors the
    /// per-layer Full-attention + Standard-MLP serialization branch in
    /// `Qwen35Inner::save_model_sync`.
    ///
    /// DENSE-ONLY: callers MUST gate on `!has_quantized_weights()` first —
    /// this emits `Linear::get_weight()` (the dense slot), which is only
    /// faithful for a bf16 head. Attention biases are intentionally omitted
    /// (the loader does not require them, and the surrounding `save_model_sync`
    /// likewise never serializes attention biases for the base layers).
    pub fn get_parameters(&self) -> HashMap<String, MxArray> {
        let mut params = HashMap::new();

        // Top-level norms + fc projection.
        params.insert(
            "mtp.pre_fc_norm_hidden.weight".to_string(),
            self.pre_fc_norm_hidden.get_weight(),
        );
        params.insert(
            "mtp.pre_fc_norm_embedding.weight".to_string(),
            self.pre_fc_norm_embedding.get_weight(),
        );
        params.insert("mtp.norm.weight".to_string(), self.norm.get_weight());
        params.insert("mtp.fc.weight".to_string(), self.fc.get_weight());

        // Per-MTP-layer weights. MTP layers are full-attention + dense MLP
        // (enforced in `new`); the loader's required-key set is exactly
        // these `.weight` tensors.
        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = format!("mtp.layers.{i}");
            if let AttentionType::Full(attn) = &layer.attn {
                params.insert(
                    format!("{prefix}.self_attn.q_proj.weight"),
                    attn.get_q_proj_weight(),
                );
                params.insert(
                    format!("{prefix}.self_attn.k_proj.weight"),
                    attn.get_k_proj_weight(),
                );
                params.insert(
                    format!("{prefix}.self_attn.v_proj.weight"),
                    attn.get_v_proj_weight(),
                );
                params.insert(
                    format!("{prefix}.self_attn.o_proj.weight"),
                    attn.get_o_proj_weight(),
                );
                params.insert(
                    format!("{prefix}.self_attn.q_norm.weight"),
                    attn.get_q_norm_weight(),
                );
                params.insert(
                    format!("{prefix}.self_attn.k_norm.weight"),
                    attn.get_k_norm_weight(),
                );
            }
            match &layer.mlp {
                MLPType::Dense(mlp) => {
                    params.insert(
                        format!("{prefix}.mlp.gate_proj.weight"),
                        mlp.get_gate_proj_weight(),
                    );
                    params.insert(
                        format!("{prefix}.mlp.up_proj.weight"),
                        mlp.get_up_proj_weight(),
                    );
                    params.insert(
                        format!("{prefix}.mlp.down_proj.weight"),
                        mlp.get_down_proj_weight(),
                    );
                }
                MLPType::MoE(moe) => {
                    params.insert(format!("{prefix}.mlp.gate.weight"), moe.get_gate_weight());
                    let switch_mlp = moe.get_switch_mlp();
                    params.insert(
                        format!("{prefix}.mlp.switch_mlp.gate_proj.weight"),
                        switch_mlp.get_gate_proj_weight(),
                    );
                    params.insert(
                        format!("{prefix}.mlp.switch_mlp.up_proj.weight"),
                        switch_mlp.get_up_proj_weight(),
                    );
                    params.insert(
                        format!("{prefix}.mlp.switch_mlp.down_proj.weight"),
                        switch_mlp.get_down_proj_weight(),
                    );
                    params.insert(
                        format!("{prefix}.mlp.shared_expert.gate_proj.weight"),
                        moe.get_shared_expert_gate_proj_weight(),
                    );
                    params.insert(
                        format!("{prefix}.mlp.shared_expert.up_proj.weight"),
                        moe.get_shared_expert_up_proj_weight(),
                    );
                    params.insert(
                        format!("{prefix}.mlp.shared_expert.down_proj.weight"),
                        moe.get_shared_expert_down_proj_weight(),
                    );
                    params.insert(
                        format!("{prefix}.mlp.shared_expert_gate.weight"),
                        moe.get_shared_expert_gate_weight(),
                    );
                }
            }
            params.insert(
                format!("{prefix}.input_layernorm.weight"),
                layer.get_input_layernorm_weight(),
            );
            params.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                layer.get_post_attention_layernorm_weight(),
            );
        }

        params
    }
}
