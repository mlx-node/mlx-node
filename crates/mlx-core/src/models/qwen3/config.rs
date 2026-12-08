/**
 * Qwen3 Model Configuration
 */
use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::models::qwen3_moe::config::Qwen3MoeYarnScaling;
use crate::utils::gguf::GGUF_MAX_BLOCK_COUNT;

/// Maximum number of decoder layers accepted by the Qwen3 loader (matches
/// `GGUF_MAX_BLOCK_COUNT` so malformed configs or GGUFs cannot OOM during
/// per-layer weight validation or model allocation).
#[cfg(not(feature = "test-hooks"))]
pub(crate) const MAX_NUM_LAYERS: i32 = GGUF_MAX_BLOCK_COUNT as i32;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MAX_NUM_LAYERS: i32 = GGUF_MAX_BLOCK_COUNT as i32;

/// Qwen3 model configuration
#[napi(object)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen3Config {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub intermediate_size: i32,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: i32,
    pub head_dim: i32, // Dimension per attention head (e.g., 128 for Qwen3-0.6B)
    pub use_qk_norm: bool,
    pub tie_word_embeddings: bool,
    pub pad_token_id: i32,
    pub eos_token_id: i32,
    pub bos_token_id: i32,

    // Block-paged KV cache options
    /// GPU memory budget for paged KV cache in megabytes.
    /// Default: 2048 (2GB)
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub paged_cache_memory_mb: Option<u32>,

    /// Block size for paged attention (tokens per block).
    /// Default: 16
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub paged_block_size: Option<u32>,

    /// Use the block-paged KV cache adapter (`PagedKVCacheAdapter`).
    ///
    /// When `Some(true)` (the default for Qwen3), `Qwen3Inner` allocates a
    /// `BlockAllocator` + `LayerKVPool` pair and constructs a
    /// `PagedKVCacheAdapter` for cross-request KV prefix reuse (vLLM-style
    /// block-paged storage with refcounted prefix caching). When
    /// `Some(false)`, the flat (non-paged) `Vec<KVCache>` cache path is
    /// used instead.
    ///
    /// Default: true.
    #[serde(default)]
    #[napi(ts_type = "boolean | undefined")]
    pub use_block_paged_cache: Option<bool>,

    /// Persist full paged KV blocks to the SSD cold tier so warm prefixes
    /// survive process restarts. Off unless explicitly enabled.
    #[serde(default)]
    #[napi(ts_type = "boolean | undefined")]
    pub persist_paged_cache: Option<bool>,

    /// Whether attention projections carry additive biases (`attention_bias` /
    /// `qkv_bias`). Optional so existing JS/TS callers remain compatible.
    #[serde(default, alias = "qkv_bias", skip_serializing_if = "Option::is_none")]
    #[napi(ts_type = "boolean | undefined")]
    pub attention_bias: Option<bool>,

    /// Optional `rope_scaling` object (e.g. YaRN). `None` / `null` means plain
    /// unscaled RoPE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[napi(ts_type = "Record<string, unknown> | undefined")]
    pub rope_scaling: Option<serde_json::Value>,

    /// Optional nested `rope_parameters` object (Transformers v5 style).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[napi(ts_type = "Record<string, unknown> | undefined")]
    pub rope_parameters: Option<serde_json::Value>,
}

impl Qwen3Config {
    /// Enforce a bounded positive layer count (`1..=MAX_NUM_LAYERS`) before
    /// any per-layer weight validation or layer allocation.
    pub(crate) fn validate_num_layers(&self) -> Result<()> {
        if self.num_layers <= 0 || self.num_layers > MAX_NUM_LAYERS {
            return Err(Error::from_reason(format!(
                "qwen3 config: num_layers ({}) must be in 1..={MAX_NUM_LAYERS}",
                self.num_layers
            )));
        }
        Ok(())
    }

    /// Parse optional YaRN scaling from `rope_scaling` (or `rope_parameters`).
    /// Returns `Ok(None)` for unscaled / `"default"` RoPE, `Ok(Some(...))` for
    /// valid YaRN scaling with `factor > 1.0`, and `Err` for unsupported or
    /// malformed `rope_scaling` specifications.
    pub(crate) fn parsed_yarn_scaling(&self) -> Result<Option<Qwen3MoeYarnScaling>> {
        let obj = match self
            .rope_scaling
            .as_ref()
            .filter(|v| !v.is_null())
            .or_else(|| self.rope_parameters.as_ref().filter(|v| !v.is_null()))
        {
            None => return Ok(None),
            Some(v) => v.as_object().ok_or_else(|| {
                Error::from_reason(format!(
                    "qwen3 config: rope_scaling / rope_parameters must be an object, got {v}"
                ))
            })?,
        };
        let rope_type = obj
            .get("rope_type")
            .or_else(|| obj.get("type"))
            .and_then(serde_json::Value::as_str);
        match rope_type {
            None | Some("default") => Ok(None),
            Some("yarn") => {
                let factor = obj
                    .get("factor")
                    .and_then(serde_json::Value::as_f64)
                    .ok_or_else(|| {
                        Error::from_reason(
                            "qwen3 config: YaRN rope_scaling is missing numeric 'factor'",
                        )
                    })?;
                if !factor.is_finite() || factor < 1.0 {
                    return Err(Error::from_reason(format!(
                        "qwen3 config: YaRN factor must be finite and >= 1.0, got {factor}"
                    )));
                }
                if (factor - 1.0).abs() <= f64::EPSILON {
                    return Ok(None);
                }
                let orig = obj
                    .get("original_max_position_embeddings")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| {
                        Error::from_reason(
                            "qwen3 config: YaRN rope_scaling requires positive \
                             'original_max_position_embeddings'",
                        )
                    })?;
                let beta_fast = obj
                    .get("beta_fast")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(32.0);
                let beta_slow = obj
                    .get("beta_slow")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(1.0);
                let mscale = obj
                    .get("mscale")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(1.0);
                let mscale_all_dim = obj
                    .get("mscale_all_dim")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(0.0);
                if !beta_fast.is_finite()
                    || beta_fast <= 0.0
                    || !beta_slow.is_finite()
                    || beta_slow <= 0.0
                    || !mscale.is_finite()
                    || !mscale_all_dim.is_finite()
                {
                    return Err(Error::from_reason(
                        "qwen3 config: invalid YaRN beta_fast/beta_slow/mscale parameters",
                    ));
                }
                Ok(Some(Qwen3MoeYarnScaling {
                    factor,
                    original_max_position_embeddings: orig,
                    beta_fast,
                    beta_slow,
                    mscale,
                    mscale_all_dim,
                }))
            }
            Some(other) => Err(Error::from_reason(format!(
                "qwen3 config: unsupported rope_scaling type '{other}' \
                 (supported: 'default', 'yarn')"
            ))),
        }
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen3YarnScalingForTest {
    pub factor: f64,
    pub original_max_position_embeddings: u32,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
impl Qwen3Config {
    pub fn parsed_yarn_scaling_for_test(&self) -> Result<Option<Qwen3YarnScalingForTest>> {
        Ok(self
            .parsed_yarn_scaling()?
            .map(|yarn| Qwen3YarnScalingForTest {
                factor: yarn.factor,
                original_max_position_embeddings: yarn.original_max_position_embeddings,
                beta_fast: yarn.beta_fast,
                beta_slow: yarn.beta_slow,
                mscale: yarn.mscale,
                mscale_all_dim: yarn.mscale_all_dim,
            }))
    }
}
