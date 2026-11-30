use napi::bindgen_prelude::*;
use napi_derive::napi;
use serde::{Deserialize, Deserializer};

use crate::models::paged_config::PagedCacheConfig;
use crate::utils::gguf::GGUF_MAX_BLOCK_COUNT;

/// Maximum number of decoder layers accepted by the Qwen3-MoE loader (matches
/// `GGUF_MAX_BLOCK_COUNT` so malformed configs cannot OOM during per-layer
/// weight validation or allocation).
pub(crate) const MAX_NUM_LAYERS: i32 = GGUF_MAX_BLOCK_COUNT as i32;

fn default_rms_norm_eps() -> f64 {
    1e-6
}

fn default_rope_theta() -> f64 {
    1_000_000.0
}

fn default_decoder_sparse_step() -> i32 {
    1
}

/// Deserialize an optional token ID that may be an integer, an array of
/// integers (taking the first element, e.g. `"eos_token_id": [151645, 151643]`),
/// or `null`.
fn deserialize_opt_i32_or_first<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<i32>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => n
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid token id: {n}"))),
        Some(serde_json::Value::Array(arr)) => match arr.first() {
            None => Ok(None),
            Some(serde_json::Value::Number(n)) => n
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .map(Some)
                .ok_or_else(|| serde::de::Error::custom(format!("invalid token id in array: {n}"))),
            Some(other) => Err(serde::de::Error::custom(format!(
                "expected integer token id in array, got {other}"
            ))),
        },
        Some(other) => Err(serde::de::Error::custom(format!(
            "expected integer, array of integers, or null for token id, got {other}"
        ))),
    }
}

/// Parsed YaRN RoPE scaling parameters extracted from `rope_scaling` /
/// `rope_parameters`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Qwen3MoeYarnScaling {
    pub factor: f64,
    pub original_max_position_embeddings: u32,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
}

/// Qwen3-MoE model configuration (`model_type: "qwen3_moe"`).
///
/// Covers Qwen3-30B-A3B, Qwen3-30B-A3B-Instruct-2507, Qwen3-Coder-30B-A3B,
/// Qwen3-235B-A22B, and mixed dense+MoE variants (`mlp_only_layers` /
/// `decoder_sparse_step`).
#[napi(object)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen3MoeConfig {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    /// Per-head dimension. Qwen3-MoE decouples `head_dim` from
    /// `hidden_size / num_attention_heads` (e.g. 128 on 30B-A3B, not 64).
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub head_dim: Option<i32>,
    /// Dense FFN intermediate width (only required when at least one layer is
    /// dense via `mlp_only_layers` or `decoder_sparse_step > 1`).
    #[serde(default)]
    pub intermediate_size: i32,
    /// Routed MoE expert intermediate width.
    #[serde(default)]
    pub moe_intermediate_size: i32,
    /// Total number of routed experts per MoE layer (`num_experts` or
    /// `num_local_experts`).
    #[serde(default, alias = "num_local_experts")]
    pub num_experts: i32,
    /// Number of routed experts selected per token.
    #[serde(default)]
    pub num_experts_per_tok: i32,
    /// Frequency of sparse MoE layers (`(layer_idx + 1) % decoder_sparse_step == 0`).
    #[serde(default = "default_decoder_sparse_step")]
    pub decoder_sparse_step: i32,
    /// Explicit layer indices that stay dense MLP instead of MoE.
    #[serde(default)]
    pub mlp_only_layers: Vec<i32>,
    /// Whether top-k routing probabilities are renormalized to sum to 1.
    #[serde(default)]
    pub norm_topk_prob: bool,
    /// RMSNorm epsilon (`rms_norm_eps` in `config.json`).
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    /// Base RoPE frequency (`rope_theta`, default `1_000_000.0`).
    /// When top-level `rope_theta` is omitted in `config.json`, `from_json_str`
    /// populates it from `rope_parameters.rope_theta` if present.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// Optional `rope_scaling` object (e.g. YaRN). `None` / `null` means plain
    /// unscaled RoPE.
    #[serde(default)]
    #[napi(ts_type = "Record<string, unknown> | undefined")]
    pub rope_scaling: Option<serde_json::Value>,
    /// Optional nested `rope_parameters` object (Transformers v5 style).
    #[serde(default)]
    #[napi(ts_type = "Record<string, unknown> | undefined")]
    pub rope_parameters: Option<serde_json::Value>,
    pub max_position_embeddings: i32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default, alias = "qkv_bias")]
    pub attention_bias: bool,
    #[serde(default, deserialize_with = "deserialize_opt_i32_or_first")]
    #[napi(ts_type = "number | undefined")]
    pub eos_token_id: Option<i32>,
    #[serde(default, deserialize_with = "deserialize_opt_i32_or_first")]
    #[napi(ts_type = "number | undefined")]
    pub bos_token_id: Option<i32>,

    // Paged attention options (default on — pure standard-KV transformer).
    #[serde(default)]
    #[napi(ts_type = "boolean | undefined")]
    pub use_block_paged_cache: Option<bool>,
    #[serde(default, alias = "paged_block_size")]
    #[napi(ts_type = "number | undefined")]
    pub paged_cache_block_size: Option<u32>,
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub paged_cache_memory_mb: Option<u32>,
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub paged_cache_blocks: Option<u32>,
    #[serde(default)]
    #[napi(ts_type = "boolean | undefined")]
    pub persist_paged_cache: Option<bool>,
}

impl Qwen3MoeConfig {
    /// Parse `Qwen3MoeConfig` from raw JSON text, resolving nested
    /// `rope_parameters.rope_theta` when top-level `rope_theta` is absent, and
    /// running [`Self::validate`].
    pub fn from_json_str(raw_str: &str) -> Result<Self> {
        let raw: serde_json::Value = serde_json::from_str(raw_str)
            .map_err(|e| Error::from_reason(format!("Failed to parse config.json: {e}")))?;
        let mut config: Self = serde_json::from_value(raw.clone()).map_err(|e| {
            Error::from_reason(format!("Failed to deserialize Qwen3MoeConfig: {e}"))
        })?;
        if raw.get("rope_theta").is_none()
            && let Some(nested_theta) = raw
                .get("rope_parameters")
                .and_then(|p| p.get("rope_theta"))
                .and_then(serde_json::Value::as_f64)
        {
            config.rope_theta = nested_theta;
        }
        config.validate()?;
        Ok(config)
    }

    /// Effective head dimension: explicit `head_dim` wins, else
    /// `hidden_size / num_attention_heads`.
    pub fn head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Effective RoPE base frequency (`rope_theta`, falling back to
    /// `rope_parameters.rope_theta` if `rope_theta` is at its default and a
    /// nested override is present).
    pub fn effective_rope_theta(&self) -> f64 {
        if (self.rope_theta - default_rope_theta()).abs() < f64::EPSILON
            && let Some(nested) = self
                .rope_parameters
                .as_ref()
                .and_then(|p| p.get("rope_theta"))
                .and_then(serde_json::Value::as_f64)
        {
            return nested;
        }
        self.rope_theta
    }

    /// Whether decoder layer `layer_idx` uses sparse MoE (`true`) or dense MLP
    /// (`false`). Matches HF `Qwen3MoeDecoderLayer` and `mlx-lm`.
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        let idx = layer_idx as i32;
        !self.mlp_only_layers.contains(&idx)
            && self.num_experts > 0
            && self.decoder_sparse_step > 0
            && (idx + 1) % self.decoder_sparse_step == 0
    }

    /// Whether any decoder layer in `0..num_hidden_layers` is a sparse MoE layer.
    pub fn has_moe_layers(&self) -> bool {
        (0..self.num_hidden_layers.max(0) as usize).any(|i| self.is_moe_layer(i))
    }

    /// Whether any decoder layer in `0..num_hidden_layers` is a dense MLP layer.
    pub fn has_dense_layers(&self) -> bool {
        (0..self.num_hidden_layers.max(0) as usize).any(|i| !self.is_moe_layer(i))
    }

    /// Resolve the load-time default for `use_block_paged_cache`.
    /// Pure standard-KV transformer: absent (`None`) defaults to `Some(true)`.
    pub fn resolve_use_block_paged_default(configured: Option<bool>) -> Option<bool> {
        PagedCacheConfig::resolve_use_paged_default(configured, true)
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
                    "qwen3_moe config: rope_scaling / rope_parameters must be an object, got {v}"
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
                            "qwen3_moe config: YaRN rope_scaling is missing numeric 'factor'",
                        )
                    })?;
                if !factor.is_finite() || factor < 1.0 {
                    return Err(Error::from_reason(format!(
                        "qwen3_moe config: YaRN factor must be finite and >= 1.0, got {factor}"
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
                            "qwen3_moe config: YaRN rope_scaling requires positive \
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
                        "qwen3_moe config: invalid YaRN beta_fast/beta_slow/mscale parameters",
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
                "qwen3_moe config: unsupported rope_scaling type '{other}' \
                 (supported: 'default', 'yarn')"
            ))),
        }
    }

    /// Strict structural validation before any weight or pool allocation.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size <= 0
            || self.num_hidden_layers <= 0
            || self.num_attention_heads <= 0
            || self.num_key_value_heads <= 0
            || self.vocab_size <= 0
            || self.max_position_embeddings <= 0
        {
            return Err(Error::from_reason(format!(
                "qwen3_moe config has non-positive geometry: hidden_size={}, layers={}, \
                 heads={}, kv_heads={}, vocab={}, max_position_embeddings={}",
                self.hidden_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.vocab_size,
                self.max_position_embeddings,
            )));
        }
        if self.num_hidden_layers > MAX_NUM_LAYERS {
            return Err(Error::from_reason(format!(
                "qwen3_moe config: num_hidden_layers ({}) exceeds maximum supported ({MAX_NUM_LAYERS})",
                self.num_hidden_layers,
            )));
        }
        let head_dim = self.head_dim();
        if head_dim <= 0 || head_dim % 2 != 0 {
            return Err(Error::from_reason(format!(
                "qwen3_moe config: head_dim ({head_dim}) must be a positive even integer"
            )));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(Error::from_reason(format!(
                "qwen3_moe config: num_attention_heads ({}) must be a multiple of \
                 num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads,
            )));
        }
        if self.decoder_sparse_step <= 0 {
            return Err(Error::from_reason(format!(
                "qwen3_moe config: decoder_sparse_step ({}) must be positive",
                self.decoder_sparse_step
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::from_reason(format!(
                "qwen3_moe config: rms_norm_eps ({}) must be positive and finite",
                self.rms_norm_eps
            )));
        }
        let theta = self.effective_rope_theta();
        if !theta.is_finite() || theta <= 0.0 {
            return Err(Error::from_reason(format!(
                "qwen3_moe config: rope_theta ({theta}) must be positive and finite"
            )));
        }
        if self.has_moe_layers() {
            if self.num_experts <= 0 {
                return Err(Error::from_reason(format!(
                    "qwen3_moe config: num_experts ({}) must be positive",
                    self.num_experts
                )));
            }
            if self.num_experts_per_tok <= 0 || self.num_experts_per_tok > self.num_experts {
                return Err(Error::from_reason(format!(
                    "qwen3_moe config: num_experts_per_tok ({}) must be in 1..={}",
                    self.num_experts_per_tok, self.num_experts
                )));
            }
            if self.moe_intermediate_size <= 0 {
                return Err(Error::from_reason(format!(
                    "qwen3_moe config: moe_intermediate_size ({}) must be positive for MoE layers",
                    self.moe_intermediate_size
                )));
            }
        }
        if self.has_dense_layers() && self.intermediate_size <= 0 {
            return Err(Error::from_reason(format!(
                "qwen3_moe config: intermediate_size ({}) must be positive when dense MLP layers exist",
                self.intermediate_size
            )));
        }
        self.parsed_yarn_scaling()?;
        if self.use_block_paged_cache.unwrap_or(true) {
            if let Some(block_size) = self.paged_cache_block_size
                && ![8, 16, 32].contains(&block_size)
            {
                return Err(Error::from_reason(format!(
                    "qwen3_moe config: paged_cache_block_size ({block_size}) must be 8, 16, or 32"
                )));
            }
            if let Some(blocks) = self.paged_cache_blocks
                && blocks == 0
            {
                return Err(Error::from_reason(
                    "qwen3_moe config: paged_cache_blocks must be positive when specified",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialize_qwen3_30b_a3b_config() {
        let json = r#"{
            "model_type": "qwen3_moe",
            "vocab_size": 151936,
            "hidden_size": 2048,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 6144,
            "moe_intermediate_size": 768,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "rope_scaling": null,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": false,
            "attention_bias": false,
            "eos_token_id": [151645, 151643],
            "bos_token_id": 151643
        }"#;
        let cfg = Qwen3MoeConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.num_experts, 128);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert!(cfg.norm_topk_prob);
        assert_eq!(cfg.eos_token_id, Some(151645));
        assert_eq!(cfg.bos_token_id, Some(151643));
        assert!((cfg.effective_rope_theta() - 10_000_000.0).abs() < 1e-3);
        assert!(cfg.is_moe_layer(0));
        assert!(cfg.is_moe_layer(47));
        assert!(!cfg.has_dense_layers());
        assert!(cfg.parsed_yarn_scaling().unwrap().is_none());
    }

    #[test]
    fn nested_rope_parameters_and_aliases() {
        let json = r#"{
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 512,
            "moe_intermediate_size": 256,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 2,
            "mlp_only_layers": [1],
            "qkv_bias": true,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "max_position_embeddings": 4096
        }"#;
        let cfg = Qwen3MoeConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.num_experts, 8);
        assert!(cfg.attention_bias);
        assert!((cfg.rope_theta - 500_000.0).abs() < 1e-3);
        // decoder_sparse_step=2 -> odd indices (1, 3) are sparse, minus mlp_only_layers=[1] -> only 3
        assert!(!cfg.is_moe_layer(0));
        assert!(!cfg.is_moe_layer(1));
        assert!(!cfg.is_moe_layer(2));
        assert!(cfg.is_moe_layer(3));
        assert!(cfg.has_dense_layers());
        assert!(cfg.has_moe_layers());
    }

    #[test]
    fn pure_moe_allows_omitted_dense_intermediate_size() {
        let json = r#"{
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "moe_intermediate_size": 256,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 4096
        }"#;
        let cfg = Qwen3MoeConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.intermediate_size, 0);
        assert!(!cfg.has_dense_layers());
        assert!(cfg.has_moe_layers());
    }

    #[test]
    fn yarn_rope_scaling_parses_and_rejects_unknown_types() {
        let yarn_json = r#"{
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "moe_intermediate_size": 256,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 131072,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768
            }
        }"#;
        let cfg = Qwen3MoeConfig::from_json_str(yarn_json).unwrap();
        let yarn = cfg.parsed_yarn_scaling().unwrap().expect("yarn scaling");
        assert_eq!(yarn.factor, 4.0);
        assert_eq!(yarn.original_max_position_embeddings, 32768);

        let bad_json = yarn_json.replace("\"yarn\"", "\"linear\"");
        assert!(Qwen3MoeConfig::from_json_str(&bad_json).is_err());
    }

    #[test]
    fn rejects_unbounded_num_hidden_layers() {
        for bad_layers in [0i32, -1, MAX_NUM_LAYERS + 1, 1_000_000_000, i32::MAX] {
            let json = format!(
                r#"{{
                    "vocab_size": 1024,
                    "hidden_size": 256,
                    "num_hidden_layers": {bad_layers},
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "moe_intermediate_size": 256,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "max_position_embeddings": 4096
                }}"#
            );
            assert!(
                Qwen3MoeConfig::from_json_str(&json).is_err(),
                "num_hidden_layers={bad_layers} must be rejected"
            );
        }
    }
}
