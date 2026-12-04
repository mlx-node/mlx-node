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
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct RawConfig {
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
    #[serde(default)]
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
    dflash_config: RawDFlashConfig,
}

#[derive(Clone, Debug)]
pub(crate) struct DFlash2Config {
    pub(crate) block_size: usize,
    pub(crate) mask_token_id: usize,
    pub(crate) target_layers: Vec<usize>,
    pub(super) target_num_layers: Option<usize>,
    pub(crate) hidden_size: usize,
    pub(super) intermediate_size: usize,
    pub(crate) num_hidden_layers: usize,
    pub(super) num_attention_heads: usize,
    pub(super) num_key_value_heads: usize,
    pub(super) head_dim: usize,
    pub(super) vocab_size: usize,
    pub(super) rms_norm_eps: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) max_position_embeddings: usize,
    pub(crate) sliding_window: usize,
    pub(crate) is_causal: bool,
    pub(super) conv_group_size: usize,
    pub(super) conv_kernel_size: usize,
    pub(super) selector_rank: usize,
    pub(super) selector_top_k: usize,
    pub(super) rope_theta: f64,
    pub(crate) final_logit_softcapping: Option<f32>,
    pub(crate) selector_softcap_mode: Option<String>,
    pub(crate) valid_vocab_size: Option<usize>,
    pub(crate) capture_final_norm: Option<bool>,
    pub(crate) embedding_normalization: Option<String>,
}

impl DFlash2Config {
    /// Active vocabulary width visible to the selector (`valid_vocab_size` when
    /// narrower than padded `vocab_size`, otherwise `vocab_size`).
    #[allow(dead_code)]
    pub(crate) fn effective_valid_vocab_size(&self) -> usize {
        self.valid_vocab_size.unwrap_or(self.vocab_size)
    }

    /// Post-correction selector softcap (`Some(cap)` when `cap > 0.0` and
    /// `selector_softcap_mode` is `"after_correction"` or unset).
    pub(crate) fn post_edge_softcap(&self) -> Option<f32> {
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

    pub(crate) fn validate_target(&self, target: impl Into<DFlash2TargetShape>) -> Result<()> {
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

    pub(super) fn from_raw(raw: RawConfig) -> Result<Self> {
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
    pub(crate) fn kv_ring_bytes(&self) -> u64 {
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
    pub(crate) fn lane_bytes(&self) -> u64 {
        self.kv_ring_bytes()
            .saturating_add(self.context_window_bytes())
    }

    /// Bytes of the 4-bit context window a state holds (Splash
    /// `DraftStateLayout::windowBytes`).
    pub(crate) fn context_window_bytes(&self) -> u64 {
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
    pub(crate) fn context_width(&self) -> u32 {
        self.hidden_size as u32
    }

    /// An empty context window of this draft's geometry.
    pub(crate) fn context_window(&self) -> Result<DraftContextWindow> {
        DraftContextWindow::new(self.hidden_size as u32, self.sliding_window as u32)
    }

    pub(super) fn supports_moe_execution_defaults(&self, target: [i32; 5]) -> bool {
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
    pub(super) fn supports_inkling2_execution_defaults(&self) -> bool {
        matches!(
            (self.num_attention_heads, self.num_key_value_heads),
            (32, 8) | (16, 2)
        ) && self.head_dim == 128
            && self.block_size == DFLASH2_DRAFT_PROPOSALS
            && self.sliding_window == 2048
    }
}

/// Captured once per loaded companion. A MoE or Inkling2 loader may select its
/// measured structural profile before publishing the model; later environment
/// changes cannot alter a cached graph or another model's execution policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DraftExecutionPolicy {
    pub(super) compile_override: Option<bool>,
    attention_override: Option<bool>,
    supported_moe: bool,
    dense_cuda: bool,
    inkling2_compile: bool,
    inkling2_nax: bool,
}

impl DraftExecutionPolicy {
    #[cfg(test)]
    pub(super) fn from_values(compile: Option<&str>, attention: Option<&str>) -> Self {
        Self {
            compile_override: compile.map(|value| value == "1"),
            attention_override: attention.map(|value| value == "1"),
            supported_moe: false,
            dense_cuda: false,
            inkling2_compile: false,
            inkling2_nax: false,
        }
    }

    pub(super) fn capture() -> Self {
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
    /// attention when the checkpoint matches the supported `32Q/8KV/128D`,
    /// 8-row block, 2048-window draft geometry (both Inkling-2-Mini and dense
    /// Qwen3.8 27B).
    pub(super) fn default_for_config(config: &DFlash2Config) -> Self {
        let policy = Self::capture();
        if config.supports_inkling2_execution_defaults() && unsafe { sys::mlx_metal_is_available() }
        {
            let nax = unsafe { sys::mlx_metal_is_nax_available() };
            policy.with_inkling2_metal_profile(true, nax)
        } else {
            policy
        }
    }

    pub(super) fn with_moe_profile(mut self, supported: bool) -> Self {
        self.supported_moe = supported;
        self
    }

    pub(super) fn with_dense_cuda_profile(mut self, supported: bool) -> Self {
        self.dense_cuda = supported;
        self
    }

    pub(super) fn with_inkling2_metal_profile(mut self, compile: bool, nax: bool) -> Self {
        self.inkling2_compile = compile;
        self.inkling2_nax = nax;
        self
    }

    pub(super) fn compile_draft(self) -> bool {
        self.compile_override
            .unwrap_or(self.supported_moe || self.dense_cuda || self.inkling2_compile)
    }

    pub(super) fn tensor_attention(self) -> bool {
        self.attention_override
            .unwrap_or(self.supported_moe || self.inkling2_nax)
    }
}

#[cfg(test)]
mod default_policy_tests {
    use super::*;

    #[test]
    fn dense_qwen38_geometry_auto_enables_metal_compile_and_nax_defaults() {
        if std::env::var_os("MLX_DFLASH2_COMPILE_DRAFT").is_some()
            || std::env::var_os("MLX_DFLASH2_ATTENTION_NAX").is_some()
        {
            return;
        }
        let qwen38 = DFlash2Config {
            block_size: DFLASH2_DRAFT_PROPOSALS,
            mask_token_id: 248_070,
            target_layers: vec![1, 16, 31, 46, 61],
            target_num_layers: Some(64),
            hidden_size: 5120,
            intermediate_size: 17_408,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 262_144,
            sliding_window: 2048,
            is_causal: false,
            conv_group_size: 16,
            conv_kernel_size: 2,
            selector_rank: 256,
            selector_top_k: 16,
            rope_theta: 10_000_000.0,
            final_logit_softcapping: None,
            selector_softcap_mode: None,
            valid_vocab_size: None,
            capture_final_norm: None,
            embedding_normalization: None,
        };
        let policy = DraftExecutionPolicy::default_for_config(&qwen38);
        let metal = unsafe { sys::mlx_metal_is_available() };
        let nax = metal && unsafe { sys::mlx_metal_is_nax_available() };
        assert_eq!(policy.compile_draft(), metal);
        assert_eq!(policy.tensor_attention(), nax);
    }

    #[test]
    fn radixark_qwen4_35b_dflash2_json_config_parses_and_enables_metal_defaults() {
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "attention_value_scale": null,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248_070,
                "num_target_layers": null,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [1, 8, 16, 24, 32]
            },
            "dtype": "bfloat16",
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "is_causal": true,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],
            "max_position_embeddings": 262_144,
            "model_type": "qwen3",
            "num_attention_heads": 16,
            "num_hidden_layers": 5,
            "num_key_value_heads": 2,
            "num_target_layers": null,
            "projector_type": null,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10_000_000, "rope_type": "default"},
            "sliding_window": 2048,
            "vocab_size": 248_320
        });
        let raw: RawConfig = serde_json::from_value(json.clone()).unwrap();
        let cfg = DFlash2Config::from_raw(raw).unwrap();
        assert_eq!(cfg.target_num_layers, None);
        assert!(cfg.is_causal);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.target_layers, vec![1, 8, 16, 24, 32]);
        assert!(cfg.supports_inkling2_execution_defaults());
        cfg.validate_target(DFlash2TargetShape::new(2048, 248_320, 40))
            .unwrap();
        // Out-of-range layer still fails even when `target_num_layers` is `None`.
        assert!(
            cfg.validate_target(DFlash2TargetShape::new(2048, 248_320, 32))
                .is_err()
        );
        assert!(
            cfg.validate_target(DFlash2TargetShape::new(2560, 248_320, 40))
                .is_err()
        );

        if std::env::var_os("MLX_DFLASH2_COMPILE_DRAFT").is_none()
            && std::env::var_os("MLX_DFLASH2_ATTENTION_NAX").is_none()
        {
            let policy = DraftExecutionPolicy::default_for_config(&cfg);
            let metal = unsafe { sys::mlx_metal_is_available() };
            let nax = metal && unsafe { sys::mlx_metal_is_nax_available() };
            assert_eq!(policy.compile_draft(), metal);
            assert_eq!(policy.tensor_attention(), nax);
        }

        // Non-null `projector_type` and `attention_value_scale` must fail loudly.
        let mut bad_proj = json.clone();
        bad_proj["projector_type"] = serde_json::json!("mlp");
        let err = DFlash2Config::from_raw(serde_json::from_value(bad_proj).unwrap()).unwrap_err();
        assert!(err.reason.contains("projector_type"), "{}", err.reason);

        let mut bad_scale = json.clone();
        bad_scale["attention_value_scale"] = serde_json::json!(0.5);
        let err = DFlash2Config::from_raw(serde_json::from_value(bad_scale).unwrap()).unwrap_err();
        assert!(
            err.reason.contains("attention_value_scale"),
            "{}",
            err.reason
        );

        // Conflicting `num_target_layers` must be rejected.
        let mut conflict = json;
        conflict["num_target_layers"] = serde_json::json!(40);
        conflict["dflash_config"]["num_target_layers"] = serde_json::json!(48);
        let err = DFlash2Config::from_raw(serde_json::from_value(conflict).unwrap()).unwrap_err();
        assert!(err.reason.contains("conflicting"), "{}", err.reason);
    }
}
