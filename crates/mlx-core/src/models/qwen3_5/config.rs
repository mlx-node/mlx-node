use napi_derive::napi;

/// Qwen3.5 model configuration (dense variant).
///
/// For MoE models, use `Qwen3_5MoeConfig` from `qwen3_5_moe`.
#[napi(object)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen3_5Config {
    // Standard transformer fields
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub intermediate_size: i32,
    pub rms_norm_eps: f64,
    pub head_dim: i32,
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    pub max_position_embeddings: i32,
    pub pad_token_id: i32,
    pub eos_token_id: i32,
    pub bos_token_id: i32,

    // Linear attention (GatedDeltaNet) fields
    #[serde(default = "default_linear_num_value_heads")]
    pub linear_num_value_heads: i32,
    #[serde(default = "default_linear_num_key_heads")]
    pub linear_num_key_heads: i32,
    #[serde(default = "default_linear_key_head_dim")]
    pub linear_key_head_dim: i32,
    #[serde(default = "default_linear_value_head_dim")]
    pub linear_value_head_dim: i32,
    #[serde(default = "default_linear_conv_kernel_dim")]
    pub linear_conv_kernel_dim: i32,
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: i32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,

    // Block-paged pool options.
    /// Ceiling of the paged KV pool in MiB, at most the memory plan's.
    /// Default: the memory plan's.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub paged_cache_memory_mb: Option<u32>,

    /// Block size for paged attention (tokens per block).
    /// Default: 16.
    #[serde(default)]
    #[napi(ts_type = "number | undefined")]
    pub paged_block_size: Option<u32>,

    /// Number of MTP (Multi-Token Prediction) head layers shipped with the
    /// checkpoint. Populated from `mtp_num_hidden_layers` /
    /// `num_nextn_predict_layers` in `config.json`. `0` means the
    /// checkpoint has no MTP heads and the speculative-decode path is
    /// unavailable.
    #[serde(default)]
    pub n_mtp_layers: i32,

    /// Internal layout marker written by native Qwen3.5/3.8 GGUF conversion.
    /// `Some("tiled")` keeps llama.cpp's value-head order and lets GDN map
    /// value head h to key head h % Hk without permuting packed weights.
    #[serde(default)]
    #[napi(ts_type = "string | undefined")]
    pub qwen35_gguf_gdn_layout: Option<String>,

    /// Element format of the block-paged pool's full-attention K/V:
    /// `"int8"` (per-(token, head) symmetric int8 rows with one fp32 scale
    /// each — half the K/V memory and read bandwidth; see
    /// `crate::array::kv_int8`) or `"bf16"`. Unset: int8 where the int8
    /// kernels serve the model (a pool, head 256, BF16 compute, a 16- or
    /// 32-token block), else BF16 — see `kv_format_for()`.
    /// Set from the `kvFormat` load option; never saved (a runtime option,
    /// like Splash `--kv-format`).
    #[serde(default, skip_serializing)]
    #[napi(ts_type = "string | undefined")]
    pub kv_format: Option<String>,

    /// YaRN of a load past the native window (`maxContextTokens`); never
    /// saved, so `max_position_embeddings` stays the native window.
    #[napi(skip_typescript)]
    #[serde(skip)]
    pub rope_scaling: Option<crate::nn::rope_scaling::RopeScaling>,
}

fn default_linear_num_value_heads() -> i32 {
    64
}
fn default_linear_num_key_heads() -> i32 {
    16
}
fn default_linear_key_head_dim() -> i32 {
    192
}
fn default_linear_value_head_dim() -> i32 {
    128
}
fn default_linear_conv_kernel_dim() -> i32 {
    4
}
fn default_full_attention_interval() -> i32 {
    4
}
fn default_partial_rotary_factor() -> f64 {
    0.25
}
fn default_rope_theta() -> f64 {
    100_000.0
}

impl Qwen3_5Config {
    /// Splash `servedContextTokens`: the native window, or the YaRN window.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn served_context_tokens(&self) -> u32 {
        self.scaling()
            .served_context_tokens(self.max_position_embeddings.max(0) as u32)
    }

    /// Splash `servedContextTokens`: the native window, or the YaRN window.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn served_context_tokens(&self) -> u32 {
        self.scaling()
            .served_context_tokens(self.max_position_embeddings.max(0) as u32)
    }

    /// The YaRN this load serves; none without `maxContextTokens` past the
    /// native window.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn scaling(&self) -> crate::nn::rope_scaling::RopeScaling {
        self.rope_scaling.unwrap_or_default()
    }

    /// The YaRN this load serves; none without `maxContextTokens` past the
    /// native window.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scaling(&self) -> crate::nn::rope_scaling::RopeScaling {
        self.rope_scaling.unwrap_or_default()
    }

    /// Tokens per paged KV block; also the granularity of DFlash2 prefix
    /// accounting.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_block_size(&self) -> u32 {
        self.paged_block_size.unwrap_or(16)
    }

    /// Tokens per paged KV block; also the granularity of DFlash2 prefix
    /// accounting.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_block_size(&self) -> u32 {
        self.paged_block_size.unwrap_or(16)
    }

    /// Bytes for one request's complete GDN state: bf16 conv history plus the
    /// f32-carried recurrent state. Full-attention K/V is accounted separately
    /// by the paged allocator.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn recurrent_state_bytes(&self) -> u64 {
        self.recurrent_state_bytes_inner()
    }

    /// Bytes for one request's complete GDN state: bf16 conv history plus the
    /// f32-carried recurrent state. Full-attention K/V is accounted separately
    /// by the paged allocator.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn recurrent_state_bytes(&self) -> u64 {
        self.recurrent_state_bytes_inner()
    }

    fn recurrent_state_bytes_inner(&self) -> u64 {
        let linear_layers = (0..self.num_layers.max(0) as usize)
            .filter(|&layer| self.is_linear_layer(layer))
            .count() as u64;
        let conv_elements = u64::try_from((self.linear_conv_kernel_dim - 1).max(0))
            .unwrap_or(0)
            .saturating_mul(u64::try_from(self.linear_conv_dim().max(0)).unwrap_or(0));
        let recurrent_elements = u64::try_from(self.linear_num_value_heads.max(0))
            .unwrap_or(0)
            .saturating_mul(u64::try_from(self.linear_value_head_dim.max(0)).unwrap_or(0))
            .saturating_mul(u64::try_from(self.linear_key_head_dim.max(0)).unwrap_or(0));
        linear_layers.saturating_mul(
            conv_elements
                .saturating_mul(2)
                .saturating_add(recurrent_elements.saturating_mul(4)),
        )
    }

    /// Returns whether a given layer index uses linear attention (GatedDeltaNet)
    /// vs full attention (Qwen3NextAttention).
    ///
    /// Rule: `(layer_idx + 1) % full_attention_interval != 0` → linear attention
    /// When `full_attention_interval <= 0`, all layers use linear attention.
    pub fn is_linear_layer(&self, layer_idx: usize) -> bool {
        if self.full_attention_interval <= 0 {
            return true;
        }
        !(layer_idx + 1).is_multiple_of(self.full_attention_interval as usize)
    }

    /// Element format of the full-attention K/V of a model that computes in
    /// `compute`. An explicit `kv_format` wins (an unparseable value is BF16 —
    /// persistence rejects it at load); otherwise int8, Splash's default,
    /// wherever the pool's int8 kernels serve the model
    /// (`KvFormat::default_for_geometry`: BF16 compute, head 256, whole GQA
    /// groups; a pool with 16- or 32-token blocks), and BF16 elsewhere, so
    /// only an explicit int8 can fail a load.
    pub fn kv_format_for(&self, compute: crate::array::DType) -> crate::transformer::KvFormat {
        use crate::transformer::KvFormat;
        match self.kv_format.as_deref() {
            Some(value) if !value.trim().is_empty() => {
                KvFormat::parse(Some(value)).unwrap_or_default()
            }
            _ => {
                let pool_block_fits = crate::models::qwen3_5::load_plan::qwen35_pool_backend()
                    && matches!(self.paged_block_size(), 16 | 32);
                match KvFormat::default_for_geometry(
                    i64::from(self.head_dim),
                    i64::from(self.num_heads),
                    i64::from(self.num_kv_heads),
                    compute,
                ) {
                    KvFormat::Int8 if pool_block_fits => KvFormat::Int8,
                    _ => KvFormat::Bf16,
                }
            }
        }
    }

    /// Resolves the load's format (`requested` wins over the config) for the
    /// checkpoint's `compute` dtype and pins it into `kv_format`, so every
    /// cache and every window price after the load reads the same format.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn pin_kv_format(
        &mut self,
        requested: Option<crate::transformer::KvFormat>,
        compute: crate::array::DType,
    ) -> crate::transformer::KvFormat {
        self.pin_kv_format_inner(requested, compute)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn pin_kv_format(
        &mut self,
        requested: Option<crate::transformer::KvFormat>,
        compute: crate::array::DType,
    ) -> crate::transformer::KvFormat {
        self.pin_kv_format_inner(requested, compute)
    }

    fn pin_kv_format_inner(
        &mut self,
        requested: Option<crate::transformer::KvFormat>,
        compute: crate::array::DType,
    ) -> crate::transformer::KvFormat {
        let format = requested.unwrap_or_else(|| self.kv_format_for(compute));
        self.kv_format = Some(format.as_str().to_string());
        format
    }

    /// The K/V format of a model built from this config. A
    /// load pins it (`pin_kv_format`); an unpinned config builds a random-init
    /// model, whose weights are f32.
    pub fn kv_format(&self) -> crate::transformer::KvFormat {
        self.kv_format_for(crate::array::DType::Float32)
    }

    /// Number of full-attention layers (i.e. layers that use
    /// `Qwen3_5Attention` rather than `GatedDeltaNet`). Used to size the
    /// paged adapter's `LayerKVPool`.
    pub fn full_attention_layer_count(&self) -> usize {
        (0..self.num_layers as usize)
            .filter(|&i| !self.is_linear_layer(i))
            .count()
    }

    /// Compute the RoPE dimensions for partial rotary embedding.
    pub fn rope_dims(&self) -> i32 {
        (self.head_dim as f64 * self.partial_rotary_factor) as i32
    }

    /// Total key dimension for linear attention.
    pub fn linear_key_dim(&self) -> i32 {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Total value dimension for linear attention.
    pub fn linear_value_dim(&self) -> i32 {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Conv dimension = key_dim*2 + value_dim (q + k + v channels through conv1d).
    pub fn linear_conv_dim(&self) -> i32 {
        self.linear_key_dim() * 2 + self.linear_value_dim()
    }
}

mod moe_params_vis {
    /// MoE-specific configuration fields split out from `Qwen3_5MoeConfig`.
    ///
    /// Paired with `Qwen3_5Config` so shared Qwen3.5 components (`DecoderLayer`,
    /// `SparseMoeBlock`, `Qwen3_5MTPModule`, and the unified model core) handle
    /// both dense (`Option<&Qwen35MoeParams>` == `None`) and MoE (`Some`) without
    /// changing the public NAPI `Qwen3_5Config` or `Qwen3_5MoeConfig` structs.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct Qwen35MoeParams {
        pub num_experts: i32,
        pub num_experts_per_tok: i32,
        pub decoder_sparse_step: i32,
        pub shared_expert_intermediate_size: Option<i32>,
        pub moe_intermediate_size: Option<i32>,
        pub norm_topk_prob: bool,
        pub mlp_only_layers: Option<Vec<i32>>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use moe_params_vis::Qwen35MoeParams;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use moe_params_vis::Qwen35MoeParams;

impl Qwen35MoeParams {
    /// Returns whether a given layer should use MoE MLP.
    pub(crate) fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if self.num_experts <= 0 {
            return false;
        }
        let step = self.decoder_sparse_step;
        if step <= 0 {
            return false;
        }
        if let Some(ref mlp_only) = self.mlp_only_layers
            && mlp_only.contains(&(layer_idx as i32))
        {
            return false;
        }
        (layer_idx + 1).is_multiple_of(step as usize)
    }

    /// Bytes one decode row's MoE layer allocates that the dense view does
    /// not price: the top-k gathered inputs, the gate / up / SwiGLU and down
    /// outputs with their unsort and weighting copies, the shared expert's
    /// gate / up / SwiGLU (all bf16), and the router's bf16 logits and f32
    /// probabilities.
    #[allow(dead_code)]
    pub(crate) fn decode_row_expert_bytes(&self, base: &Qwen3_5Config) -> u64 {
        let dim = |v: i32| v.max(0) as u64;
        let top_k = dim(self.num_experts_per_tok);
        let hidden = dim(base.hidden_size);
        let expert = dim(self.moe_intermediate_size.unwrap_or(base.intermediate_size));
        let shared = dim(self
            .shared_expert_intermediate_size
            .unwrap_or(base.intermediate_size));
        let elements = top_k
            .saturating_mul(
                hidden
                    .saturating_mul(4)
                    .saturating_add(expert.saturating_mul(3)),
            )
            .saturating_add(shared.saturating_mul(3));
        elements
            .saturating_mul(2)
            .saturating_add(dim(self.num_experts).saturating_mul(6))
    }

    /// Reconstruct a full `Qwen3_5MoeConfig` from this MoE parameter set plus `base`.
    #[allow(dead_code)]
    pub(crate) fn to_moe_config(
        &self,
        base: &Qwen3_5Config,
    ) -> crate::models::qwen3_5_moe::Qwen3_5MoeConfig {
        crate::models::qwen3_5_moe::Qwen3_5MoeConfig {
            vocab_size: base.vocab_size,
            hidden_size: base.hidden_size,
            num_layers: base.num_layers,
            num_heads: base.num_heads,
            num_kv_heads: base.num_kv_heads,
            intermediate_size: base.intermediate_size,
            rms_norm_eps: base.rms_norm_eps,
            head_dim: base.head_dim,
            tie_word_embeddings: base.tie_word_embeddings,
            attention_bias: base.attention_bias,
            max_position_embeddings: base.max_position_embeddings,
            pad_token_id: base.pad_token_id,
            eos_token_id: base.eos_token_id,
            bos_token_id: base.bos_token_id,
            linear_num_value_heads: base.linear_num_value_heads,
            linear_num_key_heads: base.linear_num_key_heads,
            linear_key_head_dim: base.linear_key_head_dim,
            linear_value_head_dim: base.linear_value_head_dim,
            linear_conv_kernel_dim: base.linear_conv_kernel_dim,
            full_attention_interval: base.full_attention_interval,
            partial_rotary_factor: base.partial_rotary_factor,
            rope_theta: base.rope_theta,
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            decoder_sparse_step: self.decoder_sparse_step,
            shared_expert_intermediate_size: self.shared_expert_intermediate_size,
            moe_intermediate_size: self.moe_intermediate_size,
            norm_topk_prob: self.norm_topk_prob,
            mlp_only_layers: self.mlp_only_layers.clone(),
            paged_cache_memory_mb: base.paged_cache_memory_mb,
            paged_block_size: base.paged_block_size,
            n_mtp_layers: base.n_mtp_layers,
            qwen35_gguf_gdn_layout: base.qwen35_gguf_gdn_layout.clone(),
            kv_format: base.kv_format.clone(),
            rope_scaling: base.rope_scaling,
        }
    }
}

/// Multimodal token IDs and M-RoPE section geometry parsed from a Qwen3.5 /
/// Clairic checkpoint's `config.json`.
mod multimodal_tokens_vis {
    #[allow(dead_code)]
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct Qwen3_5MultimodalTokens {
        pub image_token_id: i32,
        pub vision_end_token_id: i32,
        pub mrope_section: Vec<i32>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use multimodal_tokens_vis::Qwen3_5MultimodalTokens;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use multimodal_tokens_vis::Qwen3_5MultimodalTokens;

impl Default for Qwen3_5MultimodalTokens {
    fn default() -> Self {
        Self {
            image_token_id: 248056,
            vision_end_token_id: 248054,
            mrope_section: vec![11, 11, 10],
        }
    }
}

/// Parse multimodal token IDs and M-RoPE section from raw `config.json` JSON.
///
/// Reads top-level `image_token_id` and `vision_end_token_id` (falling back to
/// `Qwen3_5MultimodalTokens::default()`), and resolves `mrope_section` from
/// `text_config.rope_parameters.mrope_section`,
/// `text_config.rope_scaling.mrope_section`, `rope_parameters.mrope_section`,
/// `rope_scaling.mrope_section`, or top-level `mrope_section`.
#[allow(dead_code)]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn parse_multimodal_tokens(raw: &serde_json::Value) -> Qwen3_5MultimodalTokens {
    parse_multimodal_tokens_impl(raw)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_multimodal_tokens(raw: &serde_json::Value) -> Qwen3_5MultimodalTokens {
    parse_multimodal_tokens_impl(raw)
}

fn parse_multimodal_tokens_impl(raw: &serde_json::Value) -> Qwen3_5MultimodalTokens {
    let defaults = Qwen3_5MultimodalTokens::default();
    let read_i32 = |v: &serde_json::Value, key: &str| -> Option<i32> {
        v.get(key)
            .and_then(|val| val.as_i64())
            .and_then(|n| i32::try_from(n).ok())
    };
    let read_section = |v: &serde_json::Value| -> Option<Vec<i32>> {
        let arr = v.as_array()?;
        if arr.len() != 3 {
            return None;
        }
        let mut out = Vec::with_capacity(3);
        for item in arr {
            let n = i32::try_from(item.as_i64()?).ok()?;
            out.push(n);
        }
        Some(out)
    };

    let image_token_id = read_i32(raw, "image_token_id")
        .or_else(|| {
            raw.get("text_config")
                .and_then(|tc| read_i32(tc, "image_token_id"))
        })
        .unwrap_or(defaults.image_token_id);
    let vision_end_token_id = read_i32(raw, "vision_end_token_id")
        .or_else(|| {
            raw.get("text_config")
                .and_then(|tc| read_i32(tc, "vision_end_token_id"))
        })
        .unwrap_or(defaults.vision_end_token_id);

    let mrope_section = raw
        .get("text_config")
        .and_then(|tc| tc.get("rope_parameters"))
        .and_then(|rp| rp.get("mrope_section"))
        .and_then(read_section)
        .or_else(|| {
            raw.get("text_config")
                .and_then(|tc| tc.get("rope_scaling"))
                .and_then(|rs| rs.get("mrope_section"))
                .and_then(read_section)
        })
        .or_else(|| {
            raw.get("rope_parameters")
                .and_then(|rp| rp.get("mrope_section"))
                .and_then(read_section)
        })
        .or_else(|| {
            raw.get("rope_scaling")
                .and_then(|rs| rs.get("mrope_section"))
                .and_then(read_section)
        })
        .or_else(|| raw.get("mrope_section").and_then(read_section))
        .unwrap_or(defaults.mrope_section);

    Qwen3_5MultimodalTokens {
        image_token_id,
        vision_end_token_id,
        mrope_section,
    }
}
