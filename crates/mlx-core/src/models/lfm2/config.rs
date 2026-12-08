use napi_derive::napi;

use crate::models::paged_config::PagedCacheConfig;

fn default_true() -> bool {
    true
}

fn default_rope_theta() -> f64 {
    1_000_000.0
}

fn default_block_multiple_of() -> i32 {
    256
}

fn default_block_ffn_dim_multiplier() -> f64 {
    1.0
}

/// LFM2 model configuration.
///
/// Supports LiquidAI's LFM2.5 hybrid conv+attention architecture.
/// 16 layers total: 10 conv + 6 full_attention, defined by `layer_types` array.
#[napi(object)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Lfm2Config {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_hidden_layers: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub max_position_embeddings: i32,
    pub norm_eps: f64,
    pub conv_bias: bool,
    #[serde(rename = "conv_L_cache")]
    pub conv_l_cache: i32,
    #[serde(default)]
    pub block_dim: i32,
    #[serde(default)]
    pub block_ff_dim: i32,
    #[serde(default = "default_block_multiple_of")]
    pub block_multiple_of: i32,
    #[serde(default = "default_block_ffn_dim_multiplier")]
    pub block_ffn_dim_multiplier: f64,
    #[serde(default)]
    pub block_auto_adjust_ff_dim: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    pub layer_types: Vec<String>,
    #[serde(default = "default_true")]
    pub tie_embedding: bool,
    #[serde(default)]
    pub eos_token_id: i32,
    #[serde(default)]
    pub bos_token_id: i32,
    #[serde(default)]
    pub pad_token_id: i32,

    // Paged attention options (opt-in, mirror Qwen3/Gemma4 knobs).
    /// GPU memory budget for paged KV cache in megabytes.
    /// Only used when `use_block_paged_cache` is true.
    /// Default: 2048 (2GB).
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub paged_cache_memory_mb: Option<u32>,

    /// Block size for paged attention (tokens per block).
    /// Only used when `use_block_paged_cache` is true.
    /// Default: 16.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub paged_block_size: Option<u32>,

    /// Use the new block-paged KV cache adapter (`PagedKVCacheAdapter`).
    ///
    /// Default: `true` since 2026-04-28 (parity-verified via
    /// `crates/mlx-core/tests/lfm2_paged_vs_flat_parity.rs` against real
    /// LFM2.5-1.2B weights: byte-equal greedy decode + prefix-reuse
    /// byte-equal at BF16). Wired through
    /// `Lfm2DecoderLayer::forward_paged_or_flat`.
    ///
    /// Per-layer routing: LFM2's hybrid architecture means only
    /// `full_attention` layers go through the paged adapter; conv layers
    /// stay on the existing flat `Lfm2LayerCache::Conv(ArraysCache)`
    /// storage regardless of this flag. The `LayerKVPool` is sized to
    /// the count of `full_attention` layers and indexed by
    /// attention-ordinal (via `config.full_attn_idxs()`), not by absolute
    /// layer index.
    ///
    /// Opt out with `use_block_paged_cache: Some(false)` to revert to the
    /// fully flat `Lfm2LayerCache` path on all layers.
    #[serde(default)]
    #[napi(ts_type = "boolean | undefined")]
    pub use_block_paged_cache: Option<bool>,

    /// Persist block-paged attention state and the co-keyed short-convolution
    /// sidecar to the SSD cold tier. Explicit config overrides the process-wide
    /// `MLX_PERSIST_PAGED_CACHE` default.
    #[serde(default)]
    #[napi(ts_type = "boolean | undefined")]
    pub persist_paged_cache: Option<bool>,

    // ===== LFM2.5 MoE options (`model_type: "lfm2_moe"`, e.g. lfm2.5-8b-a1b) =====
    // All optional/defaulted so existing DENSE LFM2 checkpoints parse unchanged.
    // Mirrors `mlx-lm/mlx_lm/models/lfm2_moe.py` ModelArgs.
    /// MLP intermediate size for the DENSE-in-MoE layers (`layer_idx <
    /// num_dense_layers`). Used DIRECTLY (no 2/3 `computed_ff_dim()` shrink).
    /// Only present on MoE checkpoints.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub intermediate_size: Option<i32>,

    /// Per-expert MLP intermediate size for the sparse MoE layers.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub moe_intermediate_size: Option<i32>,

    /// Total number of routed experts.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub num_experts: Option<i32>,

    /// Top-k experts selected per token.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub num_experts_per_tok: Option<i32>,

    /// Number of leading DENSE layers before MoE layers begin.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub num_dense_layers: Option<i32>,

    /// Renormalize the top-k routing weights to sum to 1 (`/(sum+1e-6)`).
    ///
    /// `Option<bool>` so TS callers may omit it (napi renders bare `bool` as
    /// required). Absent (None) is read as `true` everywhere via
    /// `.unwrap_or(true)`, matching the prior `default = "default_true"`.
    #[serde(default)]
    #[napi(ts_type = "boolean | undefined")]
    pub norm_topk_prob: Option<bool>,

    /// Add the learned per-expert bias to the routing scores BEFORE top-k
    /// (selection-only; the bias is NOT folded into the gathered weights).
    ///
    /// `Option<bool>` so TS callers may omit it (napi renders bare `bool` as
    /// required). Absent (None) is read as `true` everywhere via
    /// `.unwrap_or(true)`, matching HF `configuration_lfm2_moe.py`.
    #[serde(default)]
    #[napi(ts_type = "boolean | undefined")]
    pub use_expert_bias: Option<bool>,

    /// Post-renormalization scale applied to the gathered routing weights
    /// (HF `Lfm2MoeTopKRouter`: `routing_weights * routed_scaling_factor`).
    /// HF default is 1.0; absent on every checkpoint shipped so far but kept
    /// as a first-class field so a future checkpoint that sets it is not
    /// silently dropped.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub routed_scaling_factor: Option<f64>,
}

impl Lfm2Config {
    /// Whether the layer at `idx` is a full_attention layer.
    pub fn is_attention_layer(&self, idx: usize) -> bool {
        self.layer_types
            .get(idx)
            .is_some_and(|t| t == "full_attention")
    }

    /// Compute the effective feed-forward dimension.
    ///
    /// Matches Python MLP.__init__:
    /// ```python
    /// if auto_adjust_ff_dim:
    ///     ff_dim = int(2 * ff_dim / 3)
    ///     if ffn_dim_multiplier is not None:
    ///         ff_dim = int(ffn_dim_multiplier * ff_dim)
    ///     ff_dim = multiple_of * ((ff_dim + multiple_of - 1) // multiple_of)
    /// ```
    pub fn computed_ff_dim(&self) -> i32 {
        if self.block_auto_adjust_ff_dim {
            let mut ff = (2 * self.block_ff_dim) / 3;
            ff = (self.block_ffn_dim_multiplier * ff as f64) as i32;
            let m = self.block_multiple_of;
            m * ((ff + m - 1) / m)
        } else {
            self.block_ff_dim
        }
    }

    /// Head dimension: hidden_size / num_attention_heads.
    pub fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_attention_heads
    }

    /// Indices of full_attention layers.
    pub fn full_attn_idxs(&self) -> Vec<usize> {
        self.layer_types
            .iter()
            .enumerate()
            .filter_map(|(i, t)| if t == "full_attention" { Some(i) } else { None })
            .collect()
    }

    /// Whether this is an LFM2.5 MoE checkpoint (`model_type: "lfm2_moe"`).
    ///
    /// Detected via the presence of `num_experts` in config.json — dense
    /// LFM2 checkpoints never carry it.
    pub fn is_moe(&self) -> bool {
        self.num_experts.is_some()
    }

    /// Resolve the load-time default for `use_block_paged_cache`.
    ///
    /// Policy (pure, no I/O — isolated here for unit testing):
    /// * An explicit `Some(_)` from config.json always wins (user/converter
    ///   pinned the storage backend — never override it).
    /// * When the field is absent (`None`), default to `Some(true)` for both
    ///   dense and MoE, quantized and unquantized checkpoints. The hybrid
    ///   paged/full-attention plus ShortConv sidecar path is the production
    ///   architecture; sym8 is forced flat separately because that storage
    ///   format cannot enter the compiled paged core.
    pub fn resolve_use_block_paged_default(
        explicit: Option<bool>,
        _is_quantized: bool,
    ) -> Option<bool> {
        PagedCacheConfig::resolve_use_paged_default(explicit, true)
    }

    /// Effective `num_dense_layers`: HF `configuration_lfm2_moe.py` defaults
    /// the field to `2` when a MoE checkpoint omits it — match that default
    /// rather than silently treating every layer as MoE.
    pub fn num_dense_layers_effective(&self) -> i32 {
        self.num_dense_layers.unwrap_or(2)
    }

    /// Whether the layer at `idx` uses a sparse MoE feed-forward block.
    ///
    /// MoE layers are those at or after `num_dense_layers` in a MoE
    /// checkpoint (`mlx-lm` `lfm2_moe.py:238-245`). Dense checkpoints always
    /// return false.
    pub fn is_moe_layer(&self, idx: usize) -> bool {
        self.is_moe() && (idx as i32) >= self.num_dense_layers_effective()
    }
}
