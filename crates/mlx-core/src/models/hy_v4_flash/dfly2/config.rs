//! `config.json` parsing and target-model validation for `HY4DFlyDraftModel`
//! (`hy4_angelspec_draft`, e.g. `AngelSlim/Hy4-flash-DFly2-B6`).

use std::path::Path;

use napi::{Error, Result};
use serde::Deserialize;

use super::super::config::{Attn, HyV4FlashConfig, MoeConfig};
use super::super::spec::LOOKAHEAD_MAX;

const EXPECTED_ARCH: &str = "HY4DFlyDraftModel";
const EXPECTED_MODEL_TYPE: &str = "hy4_angelspec_draft";

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 DFly2 config: {msg}"))
}

#[derive(Debug, Deserialize)]
struct RopeParametersRaw {
    rope_theta: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawDfly2Config {
    #[serde(default)]
    architectures: Vec<String>,
    model_type: Option<String>,
    block_size: Option<usize>,
    sample_from_anchor: Option<bool>,
    mask_token_id: Option<u32>,
    vocab_size: Option<usize>,
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    rms_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    q_lora_rank: Option<usize>,
    kv_lora_rank: Option<usize>,
    qk_nope_head_dim: Option<usize>,
    qk_rope_head_dim: Option<usize>,
    v_head_dim: Option<usize>,
    gated_mla: Option<bool>,
    gating_type: Option<String>,
    learnable_sink: Option<bool>,
    attn_post_proj_norm: Option<bool>,
    rope_parameters: Option<RopeParametersRaw>,
    rope_theta: Option<f32>,
    draft_mlp_type: Option<String>,
    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    routed_expert_hidden_size: Option<usize>,
    num_shared_experts: Option<usize>,
    route_norm: Option<bool>,
    router_scaling_factor: Option<f32>,
    swiglu_limit: Option<f32>,
    sandwich_norm: Option<bool>,
    target_kv_layers: Option<Vec<usize>>,
    target_index_layer: Option<Vec<usize>>,
    target_index_topk: Option<usize>,
    mtp_fusion: Option<String>,
    enable_hidden_correction: Option<bool>,
    hidden_correction_intermediate_size: Option<usize>,
    attentive_correction: Option<bool>,
    attentive_correction_source_layer: Option<isize>,
    attentive_correction_block_keys: Option<bool>,
    attentive_correction_block_mode: Option<String>,
    attentive_correction_block_kv_in: Option<String>,
    causal_block: Option<bool>,
    dflash_causal_attn: Option<bool>,
}

/// Validated configuration for a Hy4-flash DFly2 draft model.
#[derive(Debug, Clone, PartialEq)]
pub struct Dfly2Config {
    pub block_size: usize,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub rms_norm_eps: f32,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f32,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub routed_expert_hidden_size: usize,
    pub num_shared_experts: usize,
    pub route_norm: bool,
    pub router_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub target_kv_layers: Vec<usize>,
    pub target_index_topk: usize,
    pub hidden_correction_intermediate_size: usize,
    /// Resolved draft layer index (`0..num_hidden_layers`) paired with
    /// `target_kv_layers[attentive_correction_source_layer]`.
    pub attentive_correction_source_layer: usize,
    /// Intra-block attention mask: `false` (bidirectional, default) or `true` (causal).
    pub causal_block: bool,
}

fn req<T>(opt: Option<T>, name: &str) -> Result<T> {
    opt.ok_or_else(|| bad(format!("missing required field '{name}'")))
}

impl Dfly2Config {
    /// Loads and validates `config.json` from `dir` (or directly if `dir` is a file).
    pub fn load(dir: &Path) -> Result<Self> {
        let path = if dir.is_file() {
            dir.to_path_buf()
        } else {
            dir.join("config.json")
        };
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| bad(format!("failed to read {}: {e}", path.display())))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let r: RawDfly2Config =
            serde_json::from_str(raw).map_err(|e| bad(format!("invalid JSON: {e}")))?;

        let arch_ok = r.architectures.iter().any(|a| a == EXPECTED_ARCH)
            || r.model_type.as_deref() == Some(EXPECTED_MODEL_TYPE);
        if !arch_ok {
            return Err(bad(format!(
                "unsupported draft model: architectures={:?}, model_type={:?} (expected {EXPECTED_ARCH} or {EXPECTED_MODEL_TYPE})",
                r.architectures, r.model_type
            )));
        }

        let block_size = req(r.block_size, "block_size")?;
        if block_size < 2 {
            return Err(bad(format!("block_size {block_size} must be >= 2")));
        }
        let sample_from_anchor = req(r.sample_from_anchor, "sample_from_anchor")?;
        if sample_from_anchor {
            return Err(bad("sample_from_anchor must be false for DFly2"));
        }
        let vocab_size = req(r.vocab_size, "vocab_size")?;
        let mask_token_id = req(r.mask_token_id, "mask_token_id")?;
        if vocab_size == 0 || (mask_token_id as usize) >= vocab_size {
            return Err(bad(format!(
                "mask_token_id {mask_token_id} out of range for vocab_size {vocab_size}"
            )));
        }
        let hidden_size = req(r.hidden_size, "hidden_size")?;
        let num_hidden_layers = req(r.num_hidden_layers, "num_hidden_layers")?;
        let num_attention_heads = req(r.num_attention_heads, "num_attention_heads")?;
        let rms_norm_eps = req(r.rms_norm_eps, "rms_norm_eps")?;
        if hidden_size == 0
            || num_hidden_layers == 0
            || num_attention_heads == 0
            || !rms_norm_eps.is_finite()
            || rms_norm_eps <= 0.0
        {
            return Err(bad("invalid hidden_size / num_hidden_layers / heads / eps"));
        }
        if let Some(act) = r.hidden_act.as_deref()
            && act != "silu"
        {
            return Err(bad(format!(
                "hidden_act '{act}' is unsupported, need 'silu'"
            )));
        }

        let q_lora_rank = req(r.q_lora_rank, "q_lora_rank")?;
        let kv_lora_rank = req(r.kv_lora_rank, "kv_lora_rank")?;
        let qk_nope_head_dim = req(r.qk_nope_head_dim, "qk_nope_head_dim")?;
        let qk_rope_head_dim = req(r.qk_rope_head_dim, "qk_rope_head_dim")?;
        let v_head_dim = req(r.v_head_dim, "v_head_dim")?;
        if q_lora_rank == 0
            || kv_lora_rank == 0
            || qk_nope_head_dim == 0
            || qk_rope_head_dim == 0
            || !qk_rope_head_dim.is_multiple_of(2)
            || v_head_dim == 0
        {
            return Err(bad("invalid MLA head dimensions"));
        }
        if r.gated_mla != Some(true) {
            return Err(bad("gated_mla must be true"));
        }
        if r.gating_type.as_deref() != Some("elementwise") {
            return Err(bad(format!(
                "gating_type {:?} is unsupported, need 'elementwise'",
                r.gating_type
            )));
        }
        if r.learnable_sink != Some(true) {
            return Err(bad("learnable_sink must be true"));
        }
        if r.attn_post_proj_norm != Some(true) {
            return Err(bad("attn_post_proj_norm must be true"));
        }

        let rope_theta = r
            .rope_parameters
            .as_ref()
            .and_then(|rp| rp.rope_theta)
            .or(r.rope_theta)
            .ok_or_else(|| bad("missing rope_parameters.rope_theta"))?;
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(bad(format!("invalid rope_theta {rope_theta}")));
        }

        if r.draft_mlp_type.as_deref() != Some("moe") {
            return Err(bad(format!(
                "draft_mlp_type {:?} is unsupported, need 'moe'",
                r.draft_mlp_type
            )));
        }
        let num_experts = req(r.num_experts, "num_experts")?;
        let num_experts_per_tok = req(r.num_experts_per_tok, "num_experts_per_tok")?;
        let moe_intermediate_size = req(r.moe_intermediate_size, "moe_intermediate_size")?;
        let routed_expert_hidden_size =
            req(r.routed_expert_hidden_size, "routed_expert_hidden_size")?;
        let num_shared_experts = req(r.num_shared_experts, "num_shared_experts")?;
        let route_norm = req(r.route_norm, "route_norm")?;
        let router_scaling_factor = req(r.router_scaling_factor, "router_scaling_factor")?;
        let swiglu_limit = req(r.swiglu_limit, "swiglu_limit")?;
        if num_experts == 0
            || num_experts_per_tok == 0
            || num_experts_per_tok > num_experts
            || moe_intermediate_size == 0
            || routed_expert_hidden_size == 0
            || num_shared_experts != 1
            || !route_norm
            || !router_scaling_factor.is_finite()
            || router_scaling_factor <= 0.0
            || !swiglu_limit.is_finite()
            || swiglu_limit <= 0.0
        {
            return Err(bad("invalid MoE parameters"));
        }
        if r.sandwich_norm != Some(true) {
            return Err(bad("sandwich_norm must be true"));
        }

        let target_kv_layers = req(r.target_kv_layers, "target_kv_layers")?;
        if target_kv_layers.len() != num_hidden_layers {
            return Err(bad(format!(
                "target_kv_layers len {} != num_hidden_layers {num_hidden_layers}",
                target_kv_layers.len()
            )));
        }
        let target_index_layer = req(r.target_index_layer, "target_index_layer")?;
        if target_index_layer != target_kv_layers {
            return Err(bad(format!(
                "target_index_layer {target_index_layer:?} must equal target_kv_layers {target_kv_layers:?}"
            )));
        }
        let target_index_topk = req(r.target_index_topk, "target_index_topk")?;
        if target_index_topk == 0 {
            return Err(bad("target_index_topk must be > 0"));
        }

        if r.mtp_fusion.as_deref() != Some("slot0") {
            return Err(bad(format!(
                "mtp_fusion {:?} is unsupported, need 'slot0'",
                r.mtp_fusion
            )));
        }
        if r.enable_hidden_correction != Some(true) {
            return Err(bad("enable_hidden_correction must be true"));
        }
        let hidden_correction_intermediate_size = req(
            r.hidden_correction_intermediate_size,
            "hidden_correction_intermediate_size",
        )?;
        if hidden_correction_intermediate_size == 0 {
            return Err(bad("hidden_correction_intermediate_size must be > 0"));
        }
        if r.attentive_correction != Some(true) {
            return Err(bad("attentive_correction must be true"));
        }
        let raw_src = req(
            r.attentive_correction_source_layer,
            "attentive_correction_source_layer",
        )?;
        let resolved_src = if raw_src < 0 {
            (num_hidden_layers as isize) + raw_src
        } else {
            raw_src
        };
        if resolved_src < 0 || (resolved_src as usize) >= num_hidden_layers {
            return Err(bad(format!(
                "attentive_correction_source_layer {raw_src} out of range for {num_hidden_layers} layers"
            )));
        }
        if r.attentive_correction_block_keys != Some(true) {
            return Err(bad("attentive_correction_block_keys must be true"));
        }
        if r.attentive_correction_block_mode.as_deref() != Some("gated") {
            return Err(bad(format!(
                "attentive_correction_block_mode {:?} is unsupported, need 'gated'",
                r.attentive_correction_block_mode
            )));
        }
        if r.attentive_correction_block_kv_in.as_deref() != Some("hidden_embed") {
            return Err(bad(format!(
                "attentive_correction_block_kv_in {:?} is unsupported, need 'hidden_embed'",
                r.attentive_correction_block_kv_in
            )));
        }

        let causal_block = r.causal_block.or(r.dflash_causal_attn).unwrap_or(false);

        Ok(Self {
            block_size,
            mask_token_id,
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            rms_norm_eps,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            rope_theta,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            routed_expert_hidden_size,
            num_shared_experts,
            route_norm,
            router_scaling_factor,
            swiglu_limit,
            target_kv_layers,
            target_index_topk,
            hidden_correction_intermediate_size,
            attentive_correction_source_layer: resolved_src as usize,
            causal_block,
        })
    }

    /// Validates compatibility between this draft model and a target Hy4-flash trunk.
    pub fn validate_against_target(&self, target: &HyV4FlashConfig) -> Result<()> {
        if self.vocab_size != target.vocab_size {
            return Err(bad(format!(
                "vocab_size {} != target vocab_size {}",
                self.vocab_size, target.vocab_size
            )));
        }
        if self.hidden_size != target.dim {
            return Err(bad(format!(
                "hidden_size {} != target dim {}",
                self.hidden_size, target.dim
            )));
        }
        if self.kv_lora_rank != target.mla.kv_lora_rank
            || self.qk_rope_head_dim != target.mla.rope_dim
        {
            return Err(bad(format!(
                "MLA latent/rope ({}/{}) != target ({}/{})",
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                target.mla.kv_lora_rank,
                target.mla.rope_dim
            )));
        }
        if self.block_size > LOOKAHEAD_MAX {
            return Err(bad(format!(
                "block_size {} exceeds LOOKAHEAD_MAX {LOOKAHEAD_MAX}",
                self.block_size
            )));
        }
        for &layer in &self.target_kv_layers {
            let lc = target.trunk().get(layer).ok_or_else(|| {
                bad(format!(
                    "target_kv_layer {layer} out of range for target trunk ({} layers)",
                    target.n_layers
                ))
            })?;
            if lc.attn != Attn::Indexed {
                return Err(bad(format!(
                    "target_kv_layer {layer} has {:?} attention, must be Indexed",
                    lc.attn
                )));
            }
        }
        Ok(())
    }

    /// Maximum draft tokens proposed per block (`block_size - 1`, i.e. 5 for B6).
    pub fn num_drafts(&self) -> usize {
        self.block_size - 1
    }

    /// Full query/key per-head width (`qk_nope_head_dim + qk_rope_head_dim`).
    pub fn head_dim_qk(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Cached latent KV row width (`kv_lora_rank + qk_rope_head_dim`).
    pub fn kv_row(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    /// Attention scale `1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)` (`0.0625` for 256).
    pub fn attn_scale(&self) -> f32 {
        (self.head_dim_qk() as f32).sqrt().recip()
    }

    /// Target trunk layer index paired with `attentive_correction` (e.g. `41`).
    pub fn acorr_target_kv_layer(&self) -> usize {
        self.target_kv_layers[self.attentive_correction_source_layer]
    }

    /// `MoeConfig` view matching `hy_v4_flash::ops` router helpers.
    pub fn moe_config(&self) -> MoeConfig {
        MoeConfig {
            n_experts: self.num_experts,
            n_used: self.num_experts_per_tok,
            n_shared: self.num_shared_experts,
            ff: self.moe_intermediate_size,
            latent: self.routed_expert_hidden_size,
            route_scale: self.router_scaling_factor,
            norm_topk: self.route_norm,
        }
    }
}
