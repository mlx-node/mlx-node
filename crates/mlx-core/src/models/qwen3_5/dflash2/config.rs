use mlx_sys as sys;
use napi::bindgen_prelude::*;
use serde::Deserialize;

use super::{DFLASH2_DRAFT_PROPOSALS, DFLASH2_VERIFY_ROWS, DFlash2TargetShape};
use crate::models::qwen3_5::draft_context::{DRAFT_CONTEXT_GROUP, DraftContextWindow};

#[derive(Clone, Debug, Deserialize)]
struct RawDFlashConfig {
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    mask_token_id: usize,
    selector_rank: usize,
    selector_top_k: usize,
    #[serde(alias = "target_layers")]
    target_layer_ids: Vec<usize>,
    #[serde(default)]
    num_target_layers: Option<usize>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    #[serde(default)]
    selector_softcap_mode: Option<String>,
    #[serde(default)]
    valid_vocab_size: Option<usize>,
    #[serde(default)]
    unpadded_vocab_size: Option<usize>,
    #[serde(default)]
    embedding_normalization: Option<String>,
    #[serde(default)]
    capture_final_norm: Option<bool>,
    #[serde(default)]
    target_hidden_reduction: Option<String>,
    #[serde(default)]
    projector_type: Option<String>,
    #[serde(default)]
    attention_value_scale: Option<f32>,
    #[serde(default)]
    rope_layout: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RawConfig {
    architectures: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    #[serde(default)]
    num_target_layers: Option<usize>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    max_position_embeddings: usize,
    sliding_window: usize,
    layer_types: Vec<String>,
    #[serde(default, alias = "causal")]
    is_causal: bool,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    #[serde(default)]
    selector_softcap_mode: Option<String>,
    #[serde(default)]
    valid_vocab_size: Option<usize>,
    #[serde(default)]
    unpadded_vocab_size: Option<usize>,
    #[serde(default)]
    capture_final_norm: Option<bool>,
    #[serde(default)]
    projector_type: Option<String>,
    #[serde(default)]
    attention_value_scale: Option<f32>,
    #[serde(default)]
    rope_layout: Option<String>,
    dflash_config: RawDFlashConfig,
}

impl RawConfig {
    /// Resolve whether Q/K weights use GGUF interleaved RoPE (`traditional = true`)
    /// vs HF split-half RoPE (`traditional = false`, default).
    pub(super) fn traditional_rope(&self) -> Result<bool> {
        let parse_layout = |layout: Option<&str>| -> Result<Option<bool>> {
            match layout {
                None => Ok(None),
                Some("half_split") => Ok(Some(false)),
                Some("interleaved") => Ok(Some(true)),
                Some(other) => Err(Error::from_reason(format!(
                    "unsupported DFlash2 rope_layout '{other}' (expected 'half_split' or 'interleaved')"
                ))),
            }
        };
        let top = parse_layout(self.rope_layout.as_deref())?;
        let nested = parse_layout(self.dflash_config.rope_layout.as_deref())?;
        if let (Some(a), Some(b)) = (top, nested)
            && a != b
        {
            return Err(Error::from_reason(
                "conflicting DFlash2 rope_layout values between top-level config and dflash_config",
            ));
        }
        Ok(nested.or(top).unwrap_or(false))
    }
}

#[derive(Clone, Debug, Deserialize)]
struct RawMuseGgufDFlashConfig {
    num_hidden_layers: usize,
    block_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
    #[serde(alias = "target_layer_ids")]
    target_layers: Vec<usize>,
    mask_token_id: usize,
    #[serde(default, alias = "is_causal")]
    causal: bool,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
    #[serde(default)]
    rope_layout: Option<String>,
}

#[derive(Clone, Debug)]
pub struct DFlash2Config {
    pub block_size: usize,
    pub mask_token_id: usize,
    pub target_layers: Vec<usize>,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) target_num_layers: Option<usize>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub target_num_layers: Option<usize>,
    pub hidden_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) intermediate_size: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub intermediate_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) num_hidden_layers: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub num_hidden_layers: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) num_attention_heads: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub num_attention_heads: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) num_key_value_heads: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub num_key_value_heads: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) head_dim: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub head_dim: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) vocab_size: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub vocab_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) rms_norm_eps: f64,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub rms_norm_eps: f64,
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(super) max_position_embeddings: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub is_causal: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) conv_group_size: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub conv_group_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) conv_kernel_size: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub conv_kernel_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) selector_rank: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub selector_rank: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) selector_top_k: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub selector_top_k: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(super) rope_theta: f64,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub rope_theta: f64,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) final_logit_softcapping: Option<f32>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub final_logit_softcapping: Option<f32>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) selector_softcap_mode: Option<String>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub selector_softcap_mode: Option<String>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) valid_vocab_size: Option<usize>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub valid_vocab_size: Option<usize>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) capture_final_norm: Option<bool>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub capture_final_norm: Option<bool>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) embedding_normalization: Option<String>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub embedding_normalization: Option<String>,
}

impl DFlash2Config {
    /// Active vocabulary width visible to the selector (`valid_vocab_size` when
    /// narrower than padded `vocab_size`, otherwise `vocab_size`).
    #[allow(dead_code)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn effective_valid_vocab_size(&self) -> usize {
        self.valid_vocab_size.unwrap_or(self.vocab_size)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn effective_valid_vocab_size(&self) -> usize {
        self.valid_vocab_size.unwrap_or(self.vocab_size)
    }

    /// Post-correction selector softcap (`Some(cap)` when `cap > 0.0` and
    /// `selector_softcap_mode` is `"after_correction"` or unset).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn post_edge_softcap(&self) -> Option<f32> {
        self.post_edge_softcap_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn post_edge_softcap(&self) -> Option<f32> {
        self.post_edge_softcap_inner()
    }

    fn post_edge_softcap_inner(&self) -> Option<f32> {
        if self
            .selector_softcap_mode
            .as_deref()
            .is_none_or(|mode| mode == "after_correction")
        {
            self.final_logit_softcapping.filter(|&c| c > 0.0)
        } else {
            None
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn validate_target(&self, target: impl Into<DFlash2TargetShape>) -> Result<()> {
        self.validate_target_inner(target)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn validate_target(&self, target: impl Into<DFlash2TargetShape>) -> Result<()> {
        self.validate_target_inner(target)
    }

    fn validate_target_inner(&self, target: impl Into<DFlash2TargetShape>) -> Result<()> {
        let target = target.into();
        let readable_layers = target.readable_layers();
        let invalid_tap = self
            .target_layers
            .iter()
            .copied()
            .find(|&layer| layer >= readable_layers);
        let invalid_final_norm =
            self.capture_final_norm == Some(true) && !target.reads_layer_inputs;
        let invalid_embed_norm = match self.embedding_normalization.as_deref() {
            Some("folded_rmsnorm") => !target.reads_layer_inputs,
            Some("none") => target.reads_layer_inputs,
            None => false,
            Some(_) => true,
        };
        let invalid_valid_vocab = target.valid_vocab_size == 0
            || target.valid_vocab_size > target.vocab_size
            || self.selector_top_k > target.valid_vocab_size
            || self
                .valid_vocab_size
                .is_some_and(|v| v != target.valid_vocab_size);
        let invalid_draft_softcap = self
            .final_logit_softcapping
            .is_some_and(|dc| !dc.is_finite() || dc < 0.0);
        let invalid_target_softcap = target
            .final_logit_softcapping
            .is_some_and(|tc| !tc.is_finite() || tc < 0.0);
        let target_cap = target.final_logit_softcapping.filter(|&c| c > 0.0);
        let softcap_mismatch = match (self.final_logit_softcapping, target_cap) {
            (Some(dc), Some(tc)) => dc <= 0.0 || (dc - tc).abs() > 1e-4,
            (Some(dc), None) => dc > 0.0,
            // Omitted draft softcap (`None`) inherits `target.final_logit_softcapping`
            // in `DFlash2Model::configure_target_contract` / `configure_inkling2_execution`.
            (None, _) => false,
        };
        if self.hidden_size != target.hidden_size
            || self.vocab_size != target.vocab_size
            || self.mask_token_id >= self.vocab_size
            || self
                .target_num_layers
                .is_some_and(|n| n != target.num_layers)
            || invalid_tap.is_some()
            || invalid_final_norm
            || invalid_embed_norm
            || invalid_valid_vocab
            || invalid_draft_softcap
            || invalid_target_softcap
            || softcap_mismatch
        {
            return Err(Error::from_reason(format!(
                "DFlash2/target mismatch: draft hidden={} vocab={} valid_vocab={:?} softcap={:?} embed_norm={:?} taps={:?}; target hidden={} vocab={} valid_vocab={} softcap={:?} layers={} readable={}",
                self.hidden_size,
                self.vocab_size,
                self.valid_vocab_size,
                self.final_logit_softcapping,
                self.embedding_normalization,
                self.target_layers,
                target.hidden_size,
                target.vocab_size,
                target.valid_vocab_size,
                target.final_logit_softcapping,
                target.num_layers,
                readable_layers,
            )));
        }
        Ok(())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn from_raw(raw: RawConfig) -> Result<Self> {
        Self::from_raw_inner(raw)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_raw(raw: RawConfig) -> Result<Self> {
        Self::from_raw_inner(raw)
    }

    /// Parse a Muse-Glimmer GGUF `dflash_config` JSON block (as synthesized by
    /// `muse_dflash_config_value`) OR a standalone HF `DFlash2DraftModel`
    /// `config.json` value into `(DFlash2Config, traditional_rope)`.
    ///
    /// When `dflash_json` is a flat GGUF `dflash_config` object (no nested
    /// `dflash_config` field), `vocab_size` and `target_num_layers` supply the
    /// target model geometry that the standalone drafter GGUF header omits.
    pub fn from_muse_gguf_config(
        dflash_json: &serde_json::Value,
        vocab_size: usize,
        target_num_layers: Option<usize>,
    ) -> Result<(Self, bool)> {
        if dflash_json.get("dflash_config").is_some() {
            let raw: RawConfig = serde_json::from_value(dflash_json.clone()).map_err(|e| {
                Error::from_reason(format!("Failed to parse DFlash2 config JSON: {e}"))
            })?;
            let traditional_rope = raw.traditional_rope()?;
            let mut cfg = Self::from_raw_inner(raw)?;
            if cfg.target_num_layers.is_none() {
                cfg.target_num_layers = target_num_layers;
            }
            return Ok((cfg, traditional_rope));
        }
        let raw_gguf: RawMuseGgufDFlashConfig = serde_json::from_value(dflash_json.clone())
            .map_err(|e| {
                Error::from_reason(format!(
                    "Failed to parse Muse-Glimmer GGUF dflash_config JSON: {e}"
                ))
            })?;
        let raw = RawConfig {
            architectures: vec!["DFlash2DraftModel".to_string()],
            hidden_size: raw_gguf.hidden_size,
            intermediate_size: raw_gguf.intermediate_size,
            num_hidden_layers: raw_gguf.num_hidden_layers,
            num_target_layers: target_num_layers,
            num_attention_heads: raw_gguf.num_attention_heads,
            num_key_value_heads: raw_gguf.num_key_value_heads,
            head_dim: raw_gguf.head_dim,
            vocab_size,
            rms_norm_eps: raw_gguf.rms_norm_eps,
            max_position_embeddings: raw_gguf.max_position_embeddings,
            sliding_window: raw_gguf.sliding_window,
            layer_types: vec!["sliding_attention".to_string(); raw_gguf.num_hidden_layers],
            is_causal: raw_gguf.causal,
            rope_theta: Some(raw_gguf.rope_theta),
            rope_parameters: None,
            final_logit_softcapping: None,
            selector_softcap_mode: None,
            valid_vocab_size: None,
            unpadded_vocab_size: None,
            capture_final_norm: None,
            projector_type: None,
            attention_value_scale: None,
            rope_layout: raw_gguf.rope_layout.clone(),
            dflash_config: RawDFlashConfig {
                block_size: raw_gguf.block_size,
                conv_group_size: raw_gguf.conv_group_size,
                conv_kernel_size: raw_gguf.conv_kernel_size,
                mask_token_id: raw_gguf.mask_token_id,
                selector_rank: raw_gguf.selector_rank,
                selector_top_k: raw_gguf.selector_top_k,
                target_layer_ids: raw_gguf.target_layers,
                num_target_layers: target_num_layers,
                final_logit_softcapping: None,
                selector_softcap_mode: None,
                valid_vocab_size: None,
                unpadded_vocab_size: None,
                embedding_normalization: None,
                capture_final_norm: None,
                target_hidden_reduction: None,
                projector_type: None,
                attention_value_scale: None,
                rope_layout: raw_gguf.rope_layout,
            },
        };
        let traditional_rope = raw.traditional_rope()?;
        let cfg = Self::from_raw_inner(raw)?;
        Ok((cfg, traditional_rope))
    }

    #[cfg(test)]
    pub(crate) fn from_test_json(json: &str) -> Result<Self> {
        let raw: RawConfig = serde_json::from_str(json)
            .map_err(|e| Error::from_reason(format!("invalid test DFlash2 config JSON: {e}")))?;
        Self::from_raw_inner(raw)
    }

    fn from_raw_inner(raw: RawConfig) -> Result<Self> {
        if !raw
            .architectures
            .iter()
            .any(|name| name == "DFlash2DraftModel")
        {
            return Err(Error::from_reason(
                "DFlash2 checkpoint architectures must contain DFlash2DraftModel",
            ));
        }
        let draft = raw.dflash_config;
        if let Some(ref mode) = draft.embedding_normalization
            && mode != "none"
            && mode != "folded_rmsnorm"
        {
            return Err(Error::from_reason(format!(
                "unsupported DFlash2 embedding_normalization '{mode}'"
            )));
        }
        if let Some(ref reduction) = draft.target_hidden_reduction
            && reduction != "none"
        {
            return Err(Error::from_reason(format!(
                "unsupported DFlash2 target_hidden_reduction '{reduction}'"
            )));
        }
        if let Some(pt) = draft
            .projector_type
            .as_deref()
            .or(raw.projector_type.as_deref())
        {
            return Err(Error::from_reason(format!(
                "unsupported DFlash2 projector_type '{pt}'"
            )));
        }
        if let Some(scale) = draft.attention_value_scale.or(raw.attention_value_scale) {
            return Err(Error::from_reason(format!(
                "unsupported DFlash2 attention_value_scale {scale}"
            )));
        }
        if let (Some(a), Some(b)) = (draft.num_target_layers, raw.num_target_layers)
            && a != b
        {
            return Err(Error::from_reason(format!(
                "conflicting DFlash2 num_target_layers values: {a} vs {b}"
            )));
        }
        let target_num_layers = draft.num_target_layers.or(raw.num_target_layers);
        if let (Some(a), Some(b)) = (draft.final_logit_softcapping, raw.final_logit_softcapping)
            && (!a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-4)
        {
            return Err(Error::from_reason(format!(
                "conflicting DFlash2 final_logit_softcapping values: {a} vs {b}"
            )));
        }
        let final_logit_softcapping = match draft
            .final_logit_softcapping
            .or(raw.final_logit_softcapping)
        {
            Some(cap) if !cap.is_finite() || cap < 0.0 => {
                return Err(Error::from_reason(format!(
                    "unsupported DFlash2 final_logit_softcapping {cap}"
                )));
            }
            Some(cap) => Some(cap),
            None => None,
        };
        if let (Some(a), Some(b)) = (&draft.selector_softcap_mode, &raw.selector_softcap_mode)
            && a != b
        {
            return Err(Error::from_reason(format!(
                "conflicting DFlash2 selector_softcap_mode values: '{a}' vs '{b}'"
            )));
        }
        let selector_softcap_mode = draft.selector_softcap_mode.or(raw.selector_softcap_mode);
        if let Some(ref mode) = selector_softcap_mode
            && mode != "after_correction"
        {
            return Err(Error::from_reason(format!(
                "unsupported DFlash2 selector_softcap_mode '{mode}' (only 'after_correction' is supported)"
            )));
        }
        if final_logit_softcapping.is_some_and(|cap| cap > 0.0)
            && selector_softcap_mode.as_deref() != Some("after_correction")
        {
            return Err(Error::from_reason(
                "DFlash2 final_logit_softcapping requires selector_softcap_mode = \"after_correction\"",
            ));
        }
        let mut valid_vocab_size: Option<usize> = None;
        for candidate in [
            draft.valid_vocab_size,
            draft.unpadded_vocab_size,
            raw.valid_vocab_size,
            raw.unpadded_vocab_size,
        ]
        .into_iter()
        .flatten()
        {
            if let Some(prev) = valid_vocab_size
                && prev != candidate
            {
                return Err(Error::from_reason(format!(
                    "conflicting DFlash2 valid_vocab_size/unpadded_vocab_size values: {prev} vs {candidate}"
                )));
            }
            valid_vocab_size = Some(candidate);
        }
        if let Some(valid_vocab) = valid_vocab_size
            && (valid_vocab == 0
                || valid_vocab > raw.vocab_size
                || draft.selector_top_k > valid_vocab)
        {
            return Err(Error::from_reason(format!(
                "invalid DFlash2 valid_vocab_size={valid_vocab} for vocab_size={} selector_top_k={}",
                raw.vocab_size, draft.selector_top_k
            )));
        }
        if let (Some(a), Some(b)) = (draft.capture_final_norm, raw.capture_final_norm)
            && a != b
        {
            return Err(Error::from_reason(format!(
                "conflicting DFlash2 capture_final_norm values: {a} vs {b}"
            )));
        }
        let capture_final_norm = draft.capture_final_norm.or(raw.capture_final_norm);
        let target_layers_in_range = match target_num_layers {
            Some(n) => {
                let max_tap_exclusive = if capture_final_norm == Some(false) {
                    n
                } else {
                    n.saturating_add(1)
                };
                n > 0
                    && draft
                        .target_layer_ids
                        .iter()
                        .all(|&layer| layer < max_tap_exclusive)
            }
            None => true,
        };
        let rope_theta = raw
            .rope_theta
            .or_else(|| {
                raw.rope_parameters
                    .as_ref()
                    .and_then(|value| value.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(10_000.0);
        let valid = raw.hidden_size > 0
            && raw.intermediate_size > 0
            && raw.num_hidden_layers > 0
            && raw.num_attention_heads > 0
            && raw.num_key_value_heads > 0
            && raw
                .num_attention_heads
                .is_multiple_of(raw.num_key_value_heads)
            && raw.head_dim > 0
            && raw.vocab_size > 0
            && raw.sliding_window > 1
            && raw.layer_types.len() == raw.num_hidden_layers
            && raw
                .layer_types
                .iter()
                .all(|kind| kind == "sliding_attention")
            && draft.conv_kernel_size == 2
            && draft.conv_group_size > 0
            && raw.hidden_size.is_multiple_of(draft.conv_group_size)
            && draft.selector_rank > 0
            && draft.selector_top_k > 0
            && draft.selector_top_k <= raw.vocab_size
            && !draft.target_layer_ids.is_empty()
            && target_layers_in_range
            && draft
                .target_layer_ids
                .windows(2)
                .all(|pair| pair[0] < pair[1]);
        if !valid {
            return Err(Error::from_reason(
                "unsupported DFlash2 configuration (requires sliding attention, two-tap grouped convolution, and a non-empty selector)",
            ));
        }
        // Splash `DraftAttention::contextWindowBytes`: the 4-bit context
        // window quantizes whole 64-value groups of a context row.
        if !raw.hidden_size.is_multiple_of(DRAFT_CONTEXT_GROUP as usize) {
            return Err(Error::from_reason(format!(
                "draft config hidden_size {} is not a multiple of the {DRAFT_CONTEXT_GROUP}-value context group",
                raw.hidden_size
            )));
        }
        // Splash `ModelDescriptor` draft check: the trained block holds the
        // verify rows or more, and a cycle drafts the first of them.
        if draft.block_size < DFLASH2_VERIFY_ROWS {
            return Err(Error::from_reason(format!(
                "draft config dflash_config block_size {} is less than the {DFLASH2_VERIFY_ROWS} rows a cycle drafts",
                draft.block_size
            )));
        }
        Ok(Self {
            block_size: DFLASH2_DRAFT_PROPOSALS,
            mask_token_id: draft.mask_token_id,
            target_layers: draft.target_layer_ids,
            target_num_layers,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            vocab_size: raw.vocab_size,
            rms_norm_eps: raw.rms_norm_eps,
            max_position_embeddings: raw.max_position_embeddings,
            sliding_window: raw.sliding_window,
            is_causal: raw.is_causal,
            conv_group_size: draft.conv_group_size,
            conv_kernel_size: draft.conv_kernel_size,
            selector_rank: draft.selector_rank,
            selector_top_k: draft.selector_top_k,
            rope_theta,
            final_logit_softcapping,
            selector_softcap_mode,
            valid_vocab_size,
            capture_final_norm,
            embedding_normalization: draft.embedding_normalization,
        })
    }
}

impl DFlash2Config {
    /// Bytes of every layer's BF16 K and V draft ring: `sliding_window`
    /// slots and the rows a proposal's block lands in past them.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn kv_ring_bytes(&self) -> u64 {
        self.kv_ring_bytes_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn kv_ring_bytes(&self) -> u64 {
        self.kv_ring_bytes_inner()
    }

    fn kv_ring_bytes_inner(&self) -> u64 {
        let rows = (self.sliding_window as u64)
            .max(2)
            .saturating_add(self.block_size as u64 + 1);
        (self.num_hidden_layers as u64)
            .saturating_mul(2)
            .saturating_mul(self.num_key_value_heads as u64)
            .saturating_mul(self.head_dim as u64)
            .saturating_mul(2)
            .saturating_mul(rows)
    }

    /// A lane's draft buffers beyond its GDN cells: the K/V ring and the
    /// 4-bit context window (Splash `CompositeStateLayout::laneBytes`
    /// without the cells).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn lane_bytes(&self) -> u64 {
        self.kv_ring_bytes()
            .saturating_add(self.context_window_bytes())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn lane_bytes(&self) -> u64 {
        self.kv_ring_bytes()
            .saturating_add(self.context_window_bytes())
    }

    /// Bytes of the 4-bit context window a state holds (Splash
    /// `DraftStateLayout::windowBytes`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn context_window_bytes(&self) -> u64 {
        DraftContextWindow::bytes(self.hidden_size as u32, self.sliding_window as u32)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn context_window_bytes(&self) -> u64 {
        DraftContextWindow::bytes(self.hidden_size as u32, self.sliding_window as u32)
    }

    /// The namespace's `draft` line: layers, KV heads, head size and sliding
    /// window (Splash `persistentCacheNamespace`).
    pub(crate) fn namespace_geometry(&self) -> (u32, u32, u32, u32) {
        (
            self.num_hidden_layers as u32,
            self.num_key_value_heads as u32,
            self.head_dim as u32,
            self.sliding_window as u32,
        )
    }

    /// The context window's row width (the namespace's `context` line).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn context_width(&self) -> u32 {
        self.hidden_size as u32
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn context_width(&self) -> u32 {
        self.hidden_size as u32
    }

    /// An empty context window of this draft's geometry.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn context_window(&self) -> Result<DraftContextWindow> {
        DraftContextWindow::new(self.hidden_size as u32, self.sliding_window as u32)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn context_window(&self) -> Result<DraftContextWindow> {
        DraftContextWindow::new(self.hidden_size as u32, self.sliding_window as u32)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn supports_moe_execution_defaults(&self, target: [i32; 5]) -> bool {
        self.supports_moe_execution_defaults_inner(target)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_moe_execution_defaults(&self, target: [i32; 5]) -> bool {
        self.supports_moe_execution_defaults_inner(target)
    }

    fn supports_moe_execution_defaults_inner(&self, target: [i32; 5]) -> bool {
        target == [2048, 40, 256, 8, 512]
            && self.hidden_size == 2048
            && self.intermediate_size == 6144
            && self.target_num_layers == Some(40)
            && self.target_layers.len() == 8
            && self.num_hidden_layers == 6
            && self.num_attention_heads == 32
            && self.num_key_value_heads == 8
            && self.head_dim == 128
            && self.sliding_window == 2048
            && self.block_size == 7
            && self.conv_group_size == 16
            && self.conv_kernel_size == 2
            && self.selector_rank == 256
            && self.selector_top_k == 16
    }

    /// Geometry eligibility for DFlash2 Metal NAX attention and compiled
    /// draft-body defaults (`32Q/8KV/128D` and `16Q/2KV/128D`, 8-row block,
    /// 2048 window).
    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn supports_inkling2_execution_defaults(&self) -> bool {
        self.supports_inkling2_execution_defaults_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn supports_inkling2_execution_defaults(&self) -> bool {
        self.supports_inkling2_execution_defaults_inner()
    }

    fn supports_inkling2_execution_defaults_inner(&self) -> bool {
        matches!(
            (self.num_attention_heads, self.num_key_value_heads),
            (32, 8) | (16, 2)
        ) && self.head_dim == 128
            && self.block_size == DFLASH2_DRAFT_PROPOSALS
            && self.sliding_window == 2048
    }

    /// Geometry eligibility for compiled Metal draft-body / lattice defaults:
    /// covers `32Q/8KV/128D` and `16Q/2KV/128D`, `sliding_window == 2048`, and
    /// both `block_size == 7` (`DFLASH2_DRAFT_PROPOSALS`, also NAX-eligible) and
    /// direct `block_size == 8` (`DFLASH2_VERIFY_ROWS`, compiled with generic
    /// SDPA because Metal NAX attention requires `q_rows in {8, 16}`).
    fn supports_metal_compiled_draft_inner(&self) -> bool {
        matches!(
            (self.num_attention_heads, self.num_key_value_heads),
            (32, 8) | (16, 2)
        ) && self.head_dim == 128
            && matches!(
                self.block_size,
                DFLASH2_DRAFT_PROPOSALS | DFLASH2_VERIFY_ROWS
            )
            && self.sliding_window == 2048
    }
}

/// Captured once per loaded companion. A MoE or Inkling2 loader may select its
/// measured structural profile before publishing the model; later environment
/// changes cannot alter a cached graph or another model's execution policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftExecutionPolicy {
    pub compile_override: Option<bool>,
    attention_override: Option<bool>,
    supported_moe: bool,
    dense_cuda: bool,
    inkling2_compile: bool,
    inkling2_nax: bool,
}

impl DraftExecutionPolicy {
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn from_values(compile: Option<&str>, attention: Option<&str>) -> Self {
        Self {
            compile_override: compile.map(|value| value == "1"),
            attention_override: attention.map(|value| value == "1"),
            supported_moe: false,
            dense_cuda: false,
            inkling2_compile: false,
            inkling2_nax: false,
        }
    }

    pub fn capture() -> Self {
        Self {
            compile_override: std::env::var_os("MLX_DFLASH2_COMPILE_DRAFT")
                .map(|value| value == "1"),
            attention_override: std::env::var_os("MLX_DFLASH2_ATTENTION_NAX")
                .map(|value| value == "1"),
            supported_moe: false,
            dense_cuda: false,
            inkling2_compile: false,
            inkling2_nax: false,
        }
    }

    /// Capture environment overrides and auto-enable Metal compiled draft + NAX
    /// attention when the checkpoint matches the supported `32Q/8KV/128D` or
    /// `16Q/2KV/128D`, 2048-window draft geometry (Inkling-2-Mini, dense
    /// Qwen3.8 27B, and Qwen4 35B-A3B). Direct `block_size == 8` configs enable
    /// compiled draft on Metal without NAX (`q_rows = 9`).
    pub fn default_for_config(config: &DFlash2Config) -> Self {
        let policy = Self::capture();
        if config.supports_metal_compiled_draft_inner() && unsafe { sys::mlx_metal_is_available() }
        {
            let nax = config.supports_inkling2_execution_defaults()
                && unsafe { sys::mlx_metal_is_nax_available() };
            policy.with_inkling2_metal_profile(true, nax)
        } else {
            policy
        }
    }

    pub fn with_moe_profile(mut self, supported: bool) -> Self {
        self.supported_moe = supported;
        self
    }

    pub fn with_dense_cuda_profile(mut self, supported: bool) -> Self {
        self.dense_cuda = supported;
        self
    }

    pub fn with_inkling2_metal_profile(mut self, compile: bool, nax: bool) -> Self {
        self.inkling2_compile = compile;
        self.inkling2_nax = nax;
        self
    }

    pub fn compile_draft(self) -> bool {
        self.compile_override
            .unwrap_or(self.supported_moe || self.dense_cuda || self.inkling2_compile)
    }

    pub fn tensor_attention(self) -> bool {
        self.attention_override
            .unwrap_or(self.supported_moe || self.inkling2_nax)
    }
}
