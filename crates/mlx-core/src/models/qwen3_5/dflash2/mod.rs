//! External DFlash2 drafter for dense and MoE Qwen3.5/3.8 targets.
//!
//! DFlash2 consumes the checkpoint-selected target residual streams, runs its
//! parallel draft transformer, and chooses a Markov path through the top-16
//! token candidates at each position. The drafter shares the target embedding
//! and language-model head; its checkpoint therefore contains only the draft
//! transformer, two-tap grouped dynamic convolutions, and selector codebooks.

#[cfg(not(feature = "test-hooks"))]
mod cache;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cache;
#[cfg(not(feature = "test-hooks"))]
mod compiled;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod compiled;
#[cfg(not(feature = "test-hooks"))]
mod config;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod config;
#[cfg(not(feature = "test-hooks"))]
mod layers;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod layers;
#[cfg(not(feature = "test-hooks"))]
mod loader;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod loader;
#[cfg(not(feature = "test-hooks"))]
mod selector;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod selector;
#[cfg(not(feature = "test-hooks"))]
mod spanned_head;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod spanned_head;
#[cfg(all(test, not(feature = "test-hooks")))]
#[cfg_attr(not(test), allow(dead_code))]
mod test_helpers;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(dead_code)]
pub mod test_helpers;

use std::sync::atomic::Ordering;

use mlx_sys as sys;
use napi::bindgen_prelude::*;
use rand::Rng;

#[cfg(not(feature = "test-hooks"))]
use cache::kquant_rows_merge;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cache::kquant_rows_merge;
pub use cache::{DFlash2AppendRollback, DFlash2ContextCache, DRAFT_RING_GUARD_SLOTS};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cache::{DraftKvWindow, RING_ALLOCATIONS, store_window_tail};
use compiled::CompiledDraft;
pub use config::DFlash2Config;
#[cfg(not(feature = "test-hooks"))]
use config::DraftExecutionPolicy;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use config::DraftExecutionPolicy;
#[cfg(not(feature = "test-hooks"))]
use layers::DFlash2Layer;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use layers::{DFlash2Attention, DFlash2Layer, DFlash2Mlp, GroupedDynamicCausalConv};
use layers::{DraftLayerOutput, DraftResidual};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use loader::{
    dense_linear, draft_linear, expected_tensor_shapes, quantize_draft_weight,
    validate_tensor_inventory,
};
pub use loader::{
    dflash2_file_bytes, dflash2_resident_bytes, load_dflash2, load_dflash2_from_gguf_params,
    read_dflash2_config,
};
#[cfg(not(feature = "test-hooks"))]
use selector::CandidateSelector;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use selector::CandidateSelector;
pub use selector::SelectorPath;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use selector::{device_sampled_path, normalized_selector_probs};
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub use test_helpers::{
    dflash2_config_with_context, tiny_dflash2_config, tiny_dflash2_model_for_stepper_test,
    tiny_dflash2_model_with_block, write_test_checkpoint,
};

use crate::array::{DType, MxArray};
#[cfg(not(feature = "test-hooks"))]
use crate::engine::dspark_turn::parallel_query_ids;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use crate::engine::dspark_turn::{non_causal_sliding_mask, parallel_query_ids};
use crate::models::quantized_linear::{LinearProj, QuantizedLinear};
use crate::nn::{Embedding, RMSNorm};
use crate::sampling::{SparseDistribution, is_greedy_temperature};

/// Proposals one DFlash2 cycle drafts (Splash `SPLASH_DRAFT_PROPOSAL_TOKENS`).
pub const DFLASH2_DRAFT_PROPOSALS: usize = 7;

/// Rows of the one verify graph: the anchor and the proposals (Splash
/// `SPLASH_TARGET_VERIFY_ROWS`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) const DFLASH2_VERIFY_ROWS: usize = DFLASH2_DRAFT_PROPOSALS + 1;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DFLASH2_VERIFY_ROWS: usize = DFLASH2_DRAFT_PROPOSALS + 1;

/// What a draft must match in its target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DFlash2TargetShape {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) hidden_size: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub hidden_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) vocab_size: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub vocab_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) valid_vocab_size: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub valid_vocab_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) num_layers: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub num_layers: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) final_logit_softcapping: Option<f32>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub final_logit_softcapping: Option<f32>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) reads_layer_inputs: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub reads_layer_inputs: bool,
}

impl DFlash2TargetShape {
    pub const fn new(hidden_size: usize, vocab_size: usize, num_layers: usize) -> Self {
        Self {
            hidden_size,
            vocab_size,
            valid_vocab_size: vocab_size,
            num_layers,
            final_logit_softcapping: None,
            reads_layer_inputs: false,
        }
    }

    /// Number of target layer indices a draft may tap (`num_layers`, or
    /// `num_layers + 1` when the target reads pre-layer inputs and exposes
    /// the post-final-norm residual at index `num_layers`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) const fn readable_layers(self) -> usize {
        self.num_layers + self.reads_layer_inputs as usize
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub const fn readable_layers(self) -> usize {
        self.num_layers + self.reads_layer_inputs as usize
    }
}

impl From<&super::config::Qwen3_5Config> for DFlash2TargetShape {
    fn from(target: &super::config::Qwen3_5Config) -> Self {
        Self::new(
            target.hidden_size as usize,
            target.vocab_size as usize,
            target.num_layers as usize,
        )
    }
}

mod contract_vis {
    /// Full target contract validated against a loaded DFlash2 companion: core
    /// geometry plus optional unpadded valid vocabulary size, post-correction
    /// logit softcapping, and whether `layer == num_layers` (final-norm tap) is
    /// supported by the target (e.g. Inkling-2-Mini).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct DFlash2TargetContract {
        pub hidden_size: usize,
        pub vocab_size: usize,
        pub num_layers: usize,
        pub valid_vocab_size: Option<usize>,
        pub final_logit_softcapping: Option<f32>,
        pub allow_final_norm_tap: bool,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use contract_vis::DFlash2TargetContract;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use contract_vis::DFlash2TargetContract;

impl From<DFlash2TargetShape> for DFlash2TargetContract {
    fn from(shape: DFlash2TargetShape) -> Self {
        Self {
            hidden_size: shape.hidden_size,
            vocab_size: shape.vocab_size,
            num_layers: shape.num_layers,
            valid_vocab_size: (shape.valid_vocab_size != shape.vocab_size)
                .then_some(shape.valid_vocab_size),
            final_logit_softcapping: shape.final_logit_softcapping,
            allow_final_norm_tap: shape.reads_layer_inputs,
        }
    }
}

impl From<DFlash2TargetContract> for DFlash2TargetShape {
    fn from(contract: DFlash2TargetContract) -> Self {
        Self {
            hidden_size: contract.hidden_size,
            vocab_size: contract.vocab_size,
            valid_vocab_size: contract.valid_vocab_size.unwrap_or(contract.vocab_size),
            num_layers: contract.num_layers,
            final_logit_softcapping: contract.final_logit_softcapping,
            reads_layer_inputs: contract.allow_final_norm_tap,
        }
    }
}

impl From<&super::config::Qwen3_5Config> for DFlash2TargetContract {
    fn from(target: &super::config::Qwen3_5Config) -> Self {
        DFlash2TargetShape::from(target).into()
    }
}

mod embedded_lm_head_vis {
    use super::*;

    /// Borrowed resident target `lm_head` passed into compiled embedded-input draft
    /// graphs, supporting both `LinearProj` (`Standard` BF16 or `Quantized`) and
    /// legacy `&QuantizedLinear` views (`qwen4_exp`).
    #[derive(Clone, Copy)]
    pub enum EmbeddedLmHead<'a> {
        Proj(&'a LinearProj),
        Quantized(&'a QuantizedLinear),
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(super) use embedded_lm_head_vis::EmbeddedLmHead;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use embedded_lm_head_vis::EmbeddedLmHead;

impl<'a> EmbeddedLmHead<'a> {
    fn from_target(target: &'a dyn DFlash2TargetView) -> Option<Self> {
        if let Some(proj) = target.target_lm_head_proj() {
            Some(Self::Proj(proj))
        } else {
            target.target_lm_head_qlinear().map(Self::Quantized)
        }
    }

    fn as_quantized(self) -> Option<&'a QuantizedLinear> {
        match self {
            Self::Proj(proj) => proj.as_quantized(),
            Self::Quantized(ql) => Some(ql),
        }
    }

    pub(super) fn forward_logits(self, hidden: &MxArray) -> Result<MxArray> {
        match self {
            Self::Proj(proj) => proj.forward_logits(hidden),
            Self::Quantized(ql) => ql.forward(hidden),
        }
    }

    /// Fused zero-DRAM `q4k@t64` draft `lm_head` + top-K (`1 <= top_k <= 64`)
    /// for BF16 `[B, L, H]` (`M = B * L` in `1..=32`), returning ascending
    /// `(ids [B, L, K] Int32, vals [B, L, K] Float32)` with `(max, smallest-id)`
    /// at index `K - 1` (matching `dflash2_topk16` and `greedy_path` tie-breaking).
    ///
    /// Always invokes `try_q4k_head_topk64_ascending_no_mass` with
    /// `softcap = 0.0` because DFlash2 applies `post_softcap` after
    /// predecessor-conditioned edge scoring and does not consume full-vocab
    /// softmax masses.
    pub(super) fn try_q4k_head_topk(
        self,
        hidden: &MxArray,
        valid_vocab: usize,
        top_k: usize,
    ) -> Result<Option<(MxArray, MxArray)>> {
        if hidden.ndim()? != 3 || hidden.dtype()? != DType::BFloat16 || !(1..=64).contains(&top_k) {
            return Ok(None);
        }
        let b = hidden.shape_at(0)?;
        let l = hidden.shape_at(1)?;
        let Some(m) = b.checked_mul(l) else {
            return Ok(None);
        };
        if !(1..=32).contains(&m) {
            return Ok(None);
        }
        let Some(ql) = self.as_quantized() else {
            return Ok(None);
        };
        let eff_vocab = valid_vocab.min(ql.get_weight().shape_at(0)? as usize);
        if eff_vocab < top_k {
            return Ok(None);
        }
        let Some((ids_asc, vals_asc, _masses)) =
            ql.try_q4k_head_topk64_ascending_no_mass(hidden, eff_vocab, top_k, 0.0, None)?
        else {
            return Ok(None);
        };
        let dims = [b, l, top_k as i64];
        Ok(Some((ids_asc.reshape(&dims)?, vals_asc.reshape(&dims)?)))
    }
}

/// The target's token table and vocabulary head as the draft reads them
/// (Splash `DFlashDraft::addDecode` takes `vocabularyProjection`).
pub trait DFlash2TargetView {
    /// `[1, rows, hidden]`: the token rows of `block`, whose host ids are
    /// `ids`.
    fn embed(&mut self, block: &MxArray, ids: &[i32]) -> Result<MxArray>;
    /// The head's logits of the draft's normed hidden rows.
    fn logits(&mut self, hidden: &MxArray) -> Result<MxArray>;
    /// The table and head as arrays a compiled draft may capture; `None`
    /// keeps every proposal eager unless [`Self::target_lm_head_proj`] or
    /// [`Self::target_lm_head_qlinear`] provides a resident head for
    /// embedded-input compilation or the compiled draft body runs on
    /// pre-embedded rows.
    fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)>;
    /// Resident `lm_head` projection (`Standard` BF16 or `Quantized`) when
    /// [`Self::traced`] is `None`, enabling compiled embedded-input draft
    /// graphs for both GGUF quantized and SafeTensors dense targets.
    fn target_lm_head_proj(&self) -> Option<&LinearProj> {
        None
    }
    /// Resident quantized `lm_head` projection when [`Self::traced`] is `None`
    /// (e.g., external row-table embeddings), enabling CUDA spanned draft
    /// heads and compiled embedded-input draft graphs.
    fn target_lm_head_qlinear(&self) -> Option<&QuantizedLinear> {
        None
    }
    /// Optional cap on how many leading proposal positions from the full
    /// bidirectional draft block need `lm_head` + selector output (`None` =
    /// all `max_len` positions). Exact because `CandidateSelector` is strictly
    /// left-to-right causal across positions.
    fn proposal_head_limit(&self) -> Option<usize> {
        None
    }
    /// When `true`, [`Self::logits`] is invoked on ONLY the `head_len`
    /// proposal rows `[1, head_len, hidden]` instead of the full `1 + head_len`
    /// anchor+proposal block (used by targets whose `lm_head` kernel natively
    /// projects `M = 7` without wasted anchor compute, e.g. Inkling-2-Mini).
    fn project_proposals_only(&self) -> bool {
        false
    }
}

mod target_views_vis {
    use super::*;

    /// A Qwen3.5 target: its `Embedding` and its head, or the tied table.
    pub struct DenseTargetView<'a> {
        pub embedding: &'a Embedding,
        pub lm_head: Option<&'a LinearProj>,
    }

    /// One lane in a batched multi-lane [`DFlash2Model::propose_with_batched`] wave.
    pub struct DFlash2BatchProposalLane<'a> {
        pub context: &'a mut DFlash2ContextCache,
        pub anchor: u32,
        pub temperature: f64,
        pub device_path: bool,
        pub want_confidence: bool,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use target_views_vis::{DFlash2BatchProposalLane, DenseTargetView};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use target_views_vis::{DFlash2BatchProposalLane, DenseTargetView};

impl DFlash2TargetView for DenseTargetView<'_> {
    fn embed(&mut self, block: &MxArray, _ids: &[i32]) -> Result<MxArray> {
        self.embedding.forward(block)
    }

    fn logits(&mut self, hidden: &MxArray) -> Result<MxArray> {
        match self.lm_head {
            Some(head) => {
                // Route batched 2..=4 lanes of 8 rows (`[N, 8, K]` or `[1, 8*N, K]`)
                // through `forward_lanes` NAX instead of `forward_logits` (`qmm_splitk`)
                // when the head supports the lane tier and the explicit FP32 override is off.
                let shape = hidden.shape()?;
                let fp32_override = std::env::var("MLX_DFLASH2_HEAD_FP32").is_ok_and(|v| v == "1");
                if !fp32_override
                    && shape.len() == 3
                    && hidden.dtype()? == DType::BFloat16
                    && head.lane_tier_holds(shape[2])?
                {
                    if (2..=4).contains(&shape[0]) && shape[1] == 8 {
                        return head.forward_lanes(hidden);
                    }
                    if shape[0] == 1 && shape[1] % 8 == 0 && (2..=4).contains(&(shape[1] / 8)) {
                        let lanes = shape[1] / 8;
                        let reshaped = hidden.reshape(&[lanes, 8, shape[2]])?;
                        return head.forward_lanes(&reshaped)?.reshape(&[1, shape[1], -1]);
                    }
                }
                head.forward_logits(hidden)
            }
            None => self.embedding.as_linear(hidden),
        }
    }

    fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)> {
        Some((self.embedding, self.lm_head))
    }
}

pub struct DFlash2Model {
    #[cfg(not(feature = "test-hooks"))]
    execution_policy: DraftExecutionPolicy,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub execution_policy: DraftExecutionPolicy,
    #[cfg(not(feature = "test-hooks"))]
    compiled: CompiledDraft,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub compiled: CompiledDraft,
    pub config: DFlash2Config,
    pub weight_bytes: u64,
    #[cfg(not(feature = "test-hooks"))]
    fc: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fc: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    hidden_norm: RMSNorm,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub hidden_norm: RMSNorm,
    #[cfg(not(feature = "test-hooks"))]
    layers: Vec<DFlash2Layer>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub layers: Vec<DFlash2Layer>,
    #[cfg(not(feature = "test-hooks"))]
    norm: RMSNorm,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub norm: RMSNorm,
    #[cfg(not(feature = "test-hooks"))]
    selector: CandidateSelector,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub selector: CandidateSelector,
    /// Optional `[hidden_size]` BF16 mask-token embedding shipped by a DFlash2
    /// checkpoint (`mask_embedding` in `model.safetensors` or sidecar
    /// `mask_embedding.safetensors`), spliced onto rows `1..rows` of each block.
    #[cfg(not(feature = "test-hooks"))]
    mask_embedding: Option<MxArray>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub mask_embedding: Option<MxArray>,
    /// Every layer's `k|v` context projection row-merged (`k0|v0|k1|v1|…`):
    /// the accepted rows' draft K/V for all layers in one quantized matmul.
    /// `None` when the packed formats do not merge (per-layer projections).
    #[cfg(not(feature = "test-hooks"))]
    context_kv: Option<LinearProj>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub context_kv: Option<LinearProj>,
    /// Cached 32-byte content-bound fingerprint of the loaded fusion weights
    /// (`self.fc` + `self.hidden_norm`) and config parameters.
    #[cfg(not(feature = "test-hooks"))]
    fusion_fingerprint_32: std::sync::OnceLock<[u8; 32]>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fusion_fingerprint_32: std::sync::OnceLock<[u8; 32]>,
}

impl DFlash2Model {
    /// Release any cached CUDA dense-prefill copies held by the draft projections.
    pub(crate) fn clear_cuda_dense_prefill(&self) {
        self.fc.clear_cuda_dense_prefill();
        if let Some(context_kv) = &self.context_kv {
            context_kv.clear_cuda_dense_prefill();
        }
        self.selector.hidden_projection.clear_cuda_dense_prefill();
        for layer in &self.layers {
            layer.attention.q_proj.clear_cuda_dense_prefill();
            layer.attention.k_proj.clear_cuda_dense_prefill();
            layer.attention.v_proj.clear_cuda_dense_prefill();
            layer.attention.o_proj.clear_cuda_dense_prefill();
            if let Some(qkv) = &layer.attention.qkv_proj {
                qkv.clear_cuda_dense_prefill();
            }
            layer.mlp.gate_proj.clear_cuda_dense_prefill();
            layer.mlp.up_proj.clear_cuda_dense_prefill();
            layer.mlp.down_proj.clear_cuda_dense_prefill();
            if let Some((gate_up, _)) = &layer.mlp.gate_up {
                gate_up.clear_cuda_dense_prefill();
            }
        }
    }

    /// Whether the draft attention layers apply GGUF interleaved RoPE
    /// (`traditional = true`) rather than HF split-half RoPE (`false`).
    pub fn traditional_rope(&self) -> bool {
        self.layers
            .first()
            .is_some_and(|layer| layer.attention.traditional_rope())
    }

    /// Configure whether the draft attention layers use GGUF interleaved RoPE
    /// (`traditional = true`) or HF split-half RoPE (`false`), invalidating
    /// any previously compiled draft graphs.
    pub fn set_traditional_rope(&mut self, traditional: bool) {
        if self.traditional_rope() != traditional {
            self.invalidate_compiled();
        }
        for layer in &mut self.layers {
            layer.attention.rope.traditional = traditional;
        }
    }

    /// Dense CUDA uses the same compiled whole-block draft as the supported
    /// MoE profile. Metal retains the captured dense policy unchanged.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn configure_dense_execution(&mut self) {
        self.configure_dense_execution_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn configure_dense_execution(&mut self) {
        self.configure_dense_execution_inner();
    }

    fn configure_dense_execution_inner(&mut self) {
        let cuda = crate::accelerator::cuda_ops_available();
        self.invalidate_compiled();
        self.execution_policy = self.execution_policy.with_dense_cuda_profile(cuda);
    }

    /// Called by the Inkling-2-Mini loader after `validate_target`: binds the
    /// target's unpadded active vocabulary (`200058` of `201024`) and softcap
    /// onto the selector and enables Metal compiled draft body + NAX attention
    /// (or compiled CUDA execution on CUDA hosts) when supported.
    pub(crate) fn configure_inkling2_execution(&mut self, target: DFlash2TargetShape) {
        let valid_vocab = target.valid_vocab_size.min(self.selector.vocab_size);
        if valid_vocab < self.config.vocab_size && self.config.valid_vocab_size.is_none() {
            self.config.valid_vocab_size = Some(valid_vocab);
        }
        self.selector.valid_vocab_size = Some(valid_vocab);
        if let Some(cap) = target.final_logit_softcapping.filter(|&c| c > 0.0) {
            if self.config.final_logit_softcapping.is_none() {
                self.config.final_logit_softcapping = Some(cap);
            }
            if self.config.selector_softcap_mode.is_none() {
                self.config.selector_softcap_mode = Some("after_correction".to_string());
            }
            self.selector.post_softcap = self.config.post_edge_softcap();
        }
        let supported = self.config.supports_inkling2_execution_defaults();
        let metal = unsafe { sys::mlx_metal_is_available() };
        let cuda = crate::accelerator::cuda_ops_available();
        let nax = supported && metal && unsafe { sys::mlx_metal_is_nax_available() };
        self.invalidate_compiled();
        self.execution_policy = self
            .execution_policy
            .with_inkling2_metal_profile(supported && metal, nax)
            .with_dense_cuda_profile(cuda);
        for layer in &mut self.layers {
            layer.attention.tensor_attention_enabled = self.execution_policy.tensor_attention();
        }
    }

    pub(super) fn apply_mask_embedding(&self, embedded: MxArray) -> Result<MxArray> {
        if self.mask_embedding.is_none() {
            return Ok(embedded);
        }
        self.splice_mask_embedding(&embedded)
    }

    /// Called only by the MoE loader after target validation and before the
    /// companion is published. Dense loaders retain the captured unset-off
    /// policy. Runtime hardware, dtype, shape and gradient guards still apply.
    pub(crate) fn configure_moe_execution(
        &mut self,
        target: &crate::models::qwen3_5_moe::Qwen3_5MoeConfig,
    ) {
        let target_profile = [
            target.hidden_size,
            target.num_layers,
            target.num_experts,
            target.num_experts_per_tok,
            target
                .moe_intermediate_size
                .unwrap_or(target.intermediate_size),
        ];
        let supported = self.config.supports_moe_execution_defaults(target_profile);
        // Also safe if a future internal caller changes policy after tracing:
        // erase captured graphs without clearing a prior fail-closed latch.
        self.invalidate_compiled();
        self.execution_policy = self.execution_policy.with_moe_profile(supported);
        for layer in &mut self.layers {
            layer.attention.tensor_attention_enabled = self.execution_policy.tensor_attention();
        }
    }

    pub fn validate_target(&self, target: impl Into<DFlash2TargetShape>) -> Result<()> {
        self.config.validate_target(target)
    }

    /// Validate `target` and apply target-supplied contract parameters (such as
    /// `valid_vocab_size` or `final_logit_softcapping` when a checkpoint's
    /// `config.json` omits them, e.g. `incoai/Inkling-2-Mini-DFlash2`).
    #[allow(dead_code)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn configure_target_contract(
        &mut self,
        target: impl Into<DFlash2TargetShape>,
    ) -> Result<()> {
        self.configure_target_contract_inner(target)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn configure_target_contract(
        &mut self,
        target: impl Into<DFlash2TargetShape>,
    ) -> Result<()> {
        self.configure_target_contract_inner(target)
    }

    fn configure_target_contract_inner(
        &mut self,
        target: impl Into<DFlash2TargetShape>,
    ) -> Result<()> {
        let shape = target.into();
        self.config.validate_target(shape)?;
        self.invalidate_compiled();
        let valid_vocab = shape.valid_vocab_size.min(self.selector.vocab_size);
        if valid_vocab < self.config.vocab_size || self.config.valid_vocab_size.is_some() {
            self.config.valid_vocab_size = Some(valid_vocab);
            self.selector.valid_vocab_size = Some(valid_vocab);
        }
        if let Some(cap) = shape.final_logit_softcapping.filter(|&c| c > 0.0) {
            if self.config.final_logit_softcapping.is_none() {
                self.config.final_logit_softcapping = Some(cap);
            }
            if self.config.selector_softcap_mode.is_none() {
                self.config.selector_softcap_mode = Some("after_correction".to_string());
            }
            self.selector.post_softcap = self.config.post_edge_softcap();
        }
        Ok(())
    }

    #[allow(dead_code)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn mask_embedding(&self) -> Option<&MxArray> {
        self.mask_embedding.as_ref()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn mask_embedding(&self) -> Option<&MxArray> {
        self.mask_embedding.as_ref()
    }

    /// Build `[B, 1 + mask_rows, hidden]` block embeddings from a `[B, 1, hidden]`
    /// anchor embedding and this draft's optional `mask_embedding`. Returns
    /// `Ok(None)` when the checkpoint does not ship a dedicated `mask_embedding`.
    pub(crate) fn build_block_with_mask_embedding(
        &self,
        anchor_embedded: &MxArray,
        mask_rows: i64,
    ) -> Result<Option<MxArray>> {
        let Some(mask) = self.mask_embedding.as_ref() else {
            return Ok(None);
        };
        if mask_rows <= 0 {
            return Ok(Some(anchor_embedded.clone()));
        }
        let batch = anchor_embedded.shape_at(0)?;
        let hidden = anchor_embedded.shape_at(2)?;
        let dtype = anchor_embedded.dtype()?;
        let mask = if mask.dtype()? == dtype {
            mask.clone()
        } else {
            mask.astype(dtype)?
        };
        let repeated = mask
            .reshape(&[1, 1, hidden])?
            .broadcast_to(&[batch, mask_rows, hidden])?;
        Ok(Some(MxArray::concatenate(anchor_embedded, &repeated, 1)?))
    }

    /// If this checkpoint ships a dedicated `mask_embedding`, replace rows
    /// `1..rows` of `[B, rows, hidden]` block embeddings with it; otherwise
    /// return `embedded` unchanged.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn splice_mask_embedding(&self, embedded: &MxArray) -> Result<MxArray> {
        self.splice_mask_embedding_inner(embedded)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn splice_mask_embedding(&self, embedded: &MxArray) -> Result<MxArray> {
        self.splice_mask_embedding_inner(embedded)
    }

    fn splice_mask_embedding_inner(&self, embedded: &MxArray) -> Result<MxArray> {
        if self.mask_embedding.is_none() {
            return Ok(embedded.clone());
        }
        let rows = embedded.shape_at(1)?;
        if rows <= 1 {
            return Ok(embedded.clone());
        }
        let anchor_row = embedded.slice_axis(1, 0, 1)?;
        Ok(self
            .build_block_with_mask_embedding(&anchor_row, rows - 1)?
            .unwrap_or_else(|| embedded.clone()))
    }

    /// Content-bound fingerprint of the loaded, materialized fusion weights
    /// (`self.fc` + `self.hidden_norm`) and the config parameters that govern
    /// [`crate::models::qwen3_5::draft_context::DraftContextWindow`].
    ///
    /// Computed strictly from in-memory tensors so persistent SSD caches
    /// cannot suffer TOCTOU races or miss same-size/same-mtime weight edits.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn context_fusion_fingerprint(&self) -> Result<Vec<u8>> {
        self.context_fusion_fingerprint_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn context_fusion_fingerprint(&self) -> Result<Vec<u8>> {
        self.context_fusion_fingerprint_inner()
    }

    /// Cached 32-byte content-bound fingerprint of the loaded, materialized
    /// fusion weights (`self.fc` + `self.hidden_norm`) and config parameters.
    ///
    /// Computes once via [`Self::context_fusion_fingerprint_inner`] and caches
    /// the result in `self.fusion_fingerprint_32` to avoid repeated weight
    /// readbacks across prefix-state operations.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn context_fusion_fingerprint_32(&self) -> Result<[u8; 32]> {
        self.context_fusion_fingerprint_32_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn context_fusion_fingerprint_32(&self) -> Result<[u8; 32]> {
        self.context_fusion_fingerprint_32_inner()
    }

    fn context_fusion_fingerprint_32_inner(&self) -> Result<[u8; 32]> {
        if let Some(&fp) = self.fusion_fingerprint_32.get() {
            return Ok(fp);
        }
        let bytes = self.context_fusion_fingerprint_inner()?;
        let fp: [u8; 32] = bytes.as_slice().try_into().map_err(|_| {
            Error::from_reason(format!(
                "unexpected DFlash2 context_fusion_fingerprint length {}; expected 32 bytes",
                bytes.len()
            ))
        })?;
        let _ = self.fusion_fingerprint_32.set(fp);
        Ok(fp)
    }

    fn context_fusion_fingerprint_inner(&self) -> Result<Vec<u8>> {
        fn push_array_bytes(
            components: &mut Vec<Vec<u8>>,
            tag: &[u8],
            arr: &MxArray,
        ) -> Result<()> {
            let dtype = arr.dtype()?;
            let shape = arr.shape()?;
            let mut meta = Vec::with_capacity(tag.len() + 12 + shape.len() * 8);
            meta.extend_from_slice(tag);
            meta.extend_from_slice(&(dtype as i32).to_le_bytes());
            meta.extend_from_slice(&(shape.len() as u64).to_le_bytes());
            for &dim in shape.as_ref() {
                meta.extend_from_slice(&dim.to_le_bytes());
            }
            components.push(meta);

            let raw = match dtype {
                DType::Uint8 => arr.to_uint8()?,
                DType::Int8 => arr.to_int8()?.into_iter().map(|v| v as u8).collect(),
                DType::Float16 | DType::BFloat16 => {
                    let vals = arr.to_uint16_native()?;
                    let mut out = Vec::with_capacity(vals.len() * 2);
                    for v in vals {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    out
                }
                DType::Uint32 => {
                    let vals = arr.to_uint32()?;
                    let mut out = Vec::with_capacity(vals.len() * 4);
                    for &v in vals.as_ref() {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    out
                }
                DType::Int32 => {
                    let vals = arr.to_int32()?;
                    let mut out = Vec::with_capacity(vals.len() * 4);
                    for &v in vals.as_ref() {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    out
                }
                DType::Float32 => {
                    let vals = arr.to_float32()?;
                    let mut out = Vec::with_capacity(vals.len() * 4);
                    for &v in vals.as_ref() {
                        out.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                    out
                }
            };
            components.push(raw);
            Ok(())
        }

        let mut components: Vec<Vec<u8>> = Vec::with_capacity(16);
        components.push(b"dflash2-fusion-weights:v1".to_vec());

        // Canonical config bytes governing `DraftContextWindow` tap extraction and fusion.
        let mut cfg_bytes = Vec::with_capacity(64 + self.config.target_layers.len() * 8);
        cfg_bytes.extend_from_slice(&(self.config.hidden_size as u64).to_le_bytes());
        cfg_bytes.extend_from_slice(&(self.config.sliding_window as u64).to_le_bytes());
        cfg_bytes.extend_from_slice(&(self.config.block_size as u64).to_le_bytes());
        cfg_bytes
            .extend_from_slice(&(self.config.target_num_layers.unwrap_or(0) as u64).to_le_bytes());
        cfg_bytes.extend_from_slice(&self.config.rms_norm_eps.to_bits().to_le_bytes());
        cfg_bytes.push(match self.config.capture_final_norm {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        });
        match self.config.embedding_normalization.as_deref() {
            None => cfg_bytes.push(0),
            Some(mode) => {
                cfg_bytes.push(1);
                cfg_bytes.extend_from_slice(&(mode.len() as u64).to_le_bytes());
                cfg_bytes.extend_from_slice(mode.as_bytes());
            }
        }
        cfg_bytes.extend_from_slice(&(self.config.target_layers.len() as u64).to_le_bytes());
        for &layer in &self.config.target_layers {
            cfg_bytes.extend_from_slice(&(layer as u64).to_le_bytes());
        }
        components.push(cfg_bytes);

        // `self.fc` projection metadata and exact materialized tensor bytes.
        match &self.fc {
            LinearProj::Quantized(q) => {
                let mut fc_meta = Vec::with_capacity(32 + q.mode().len());
                fc_meta.extend_from_slice(b"fc:quantized");
                fc_meta.extend_from_slice(&q.bits().to_le_bytes());
                fc_meta.extend_from_slice(&q.group_size().to_le_bytes());
                fc_meta.extend_from_slice(&(q.mode().len() as u64).to_le_bytes());
                fc_meta.extend_from_slice(q.mode().as_bytes());
                components.push(fc_meta);
                push_array_bytes(&mut components, b"fc.weight", q.get_weight())?;
                push_array_bytes(&mut components, b"fc.scales", q.get_scales())?;
                if let Some(biases) = q.get_biases() {
                    components.push(vec![1u8]);
                    push_array_bytes(&mut components, b"fc.biases", biases)?;
                } else {
                    components.push(vec![0u8]);
                }
                if let Some(outer) = q.outer_scale() {
                    push_array_bytes(&mut components, b"fc.outer_scale", outer)?;
                }
            }
            LinearProj::Standard(lin) => {
                components.push(b"fc:standard".to_vec());
                let w = lin.get_weight();
                push_array_bytes(&mut components, b"fc.weight", &w)?;
                if let Some(b) = lin.get_bias() {
                    components.push(vec![1u8]);
                    push_array_bytes(&mut components, b"fc.bias", &b)?;
                } else {
                    components.push(vec![0u8]);
                }
            }
            LinearProj::SplashTiled64Q8(sq8) => {
                components.push(b"fc:splash_tiled64_q8".to_vec());
                push_array_bytes(&mut components, b"fc.plane0", sq8.plane0())?;
                push_array_bytes(&mut components, b"fc.meta", sq8.meta())?;
                if let Some(b) = sq8.bias() {
                    components.push(vec![1u8]);
                    push_array_bytes(&mut components, b"fc.bias", b)?;
                } else {
                    components.push(vec![0u8]);
                }
            }
        }

        // `self.hidden_norm` policy, epsilon, and exact materialized scale bytes.
        let mut norm_meta = Vec::with_capacity(16);
        norm_meta.extend_from_slice(b"hidden_norm");
        norm_meta.extend_from_slice(&self.hidden_norm.eps_f32().to_bits().to_le_bytes());
        norm_meta.push(u8::from(self.hidden_norm.is_precise_f32()));
        components.push(norm_meta);
        push_array_bytes(
            &mut components,
            b"hidden_norm.weight",
            self.hidden_norm.weight(),
        )?;

        let fp = mlx_paged_attn::ColdCacheFingerprint::from_components(
            components.iter().map(Vec::as_slice),
        );
        Ok(fp.as_bytes().to_vec())
    }

    pub fn fuse_context(&self, taps: &[MxArray]) -> Result<MxArray> {
        if taps.len() != self.config.target_layers.len() || taps.is_empty() {
            return Err(Error::from_reason(format!(
                "DFlash2 expects {} target taps, got {}",
                self.config.target_layers.len(),
                taps.len()
            )));
        }
        let refs = taps.iter().collect::<Vec<_>>();
        self.hidden_norm.forward(
            &self
                .fc
                .forward(&MxArray::concatenate_many(refs, Some(2))?)?,
        )
    }

    /// Fuse multiple lanes' target layer taps (`[1, T_i, H]` per tap) into a
    /// single `[1, sum(T_i), H]` normalized context tensor using ONE `self.fc`
    /// projection and ONE `self.hidden_norm`, eliminating `N - 1` redundant
    /// per-lane `fc` + `hidden_norm` dispatches across a batched wave.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn fuse_context_batched(&self, lane_hiddens: &[&[MxArray]]) -> Result<MxArray> {
        self.fuse_context_batched_inner(lane_hiddens)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fuse_context_batched(&self, lane_hiddens: &[&[MxArray]]) -> Result<MxArray> {
        self.fuse_context_batched_inner(lane_hiddens)
    }

    fn fuse_context_batched_inner(&self, lane_hiddens: &[&[MxArray]]) -> Result<MxArray> {
        if lane_hiddens.is_empty() {
            return Err(Error::from_reason(
                "DFlash2 fuse_context_batched requires at least one lane",
            ));
        }
        let expected_taps = self.config.target_layers.len();
        let mut lane_concat = Vec::with_capacity(lane_hiddens.len());
        for (lane_idx, taps) in lane_hiddens.iter().enumerate() {
            if taps.len() != expected_taps || taps.is_empty() {
                return Err(Error::from_reason(format!(
                    "DFlash2 fuse_context_batched lane {lane_idx} expects {expected_taps} target taps, got {}",
                    taps.len()
                )));
            }
            let refs = taps.iter().collect::<Vec<_>>();
            lane_concat.push(MxArray::concatenate_many(refs, Some(2))?);
        }
        let stacked = if lane_concat.len() == 1 {
            lane_concat.pop().ok_or_else(|| {
                Error::from_reason("DFlash2 fuse_context_batched missing single lane concat")
            })?
        } else {
            MxArray::concatenate_many(lane_concat.iter().collect(), Some(1))?
        };
        self.hidden_norm.forward(&self.fc.forward(&stacked)?)
    }

    /// Embed `[N, 1 + block_len, H]` query blocks for `anchors` over `target`.
    /// When the checkpoint ships a dedicated `mask_embedding`, embeds ONLY the
    /// `N` anchor IDs (`[N, 1]`) and broadcasts `mask_embedding` into positions
    /// `1..=block_len`, avoiding `N * block_len` dead `mask_token_id` lookups.
    fn embed_query_blocks(
        &self,
        target: &mut dyn DFlash2TargetView,
        anchors: &[u32],
        block_len: usize,
    ) -> Result<MxArray> {
        let n = anchors.len();
        if self.mask_embedding.is_some() {
            let anchor_ids: Vec<i32> = anchors.iter().map(|&a| a as i32).collect();
            let anchor_block = MxArray::from_int32(&anchor_ids, &[n as i64, 1])?;
            let anchor_emb = target.embed(&anchor_block, &anchor_ids)?;
            self.build_block_with_mask_embedding(&anchor_emb, block_len as i64)?
                .ok_or_else(|| Error::from_reason("DFlash2 missing mask_embedding"))
        } else {
            let seq_len = block_len + 1;
            let mut all_ids = Vec::with_capacity(n * seq_len);
            for &anchor in anchors {
                all_ids.extend_from_slice(&parallel_query_ids(
                    anchor,
                    self.config.mask_token_id,
                    block_len,
                ));
            }
            let stacked_block = MxArray::from_int32(&all_ids, &[n as i64, seq_len as i64])?;
            target.embed(&stacked_block, &all_ids)
        }
    }

    /// Row-merge the projections that share an input so each runs as one
    /// quantized matmul: `q|k|v` and `gate|up` per layer, and every layer's
    /// `k|v` for the context append. The merge needs K-quant projections
    /// whose widths are whole Tiled64 tiles ([`kquant_rows_merge`]) and
    /// agreeing packed formats; otherwise the separate projections stay.
    /// The merged and separate projections are not bit-equal in general: the
    /// kernel tier and its split-K follow both the row count M and the width
    /// N, so at the published Qwen3.8 draft geometry on an M5 Max the merged
    /// context `k|v` differs from the per-layer projections at 1 and at 8
    /// rows. A draft K/V row's bits depend on the route and width it was
    /// projected at; only the same (route, width) reproduces it. Per-layer
    /// merges turn the originals into row views of the merged buffer (no
    /// extra bytes); the cross-layer `k|v` merge is an extra resident copy,
    /// counted in `weight_bytes`.
    #[cfg(not(feature = "test-hooks"))]
    fn merge_projections(&mut self) -> Result<()> {
        self.merge_projections_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn merge_projections(&mut self) -> Result<()> {
        self.merge_projections_inner()
    }

    fn merge_projections_inner(&mut self) -> Result<()> {
        let merge_rows = |first: &LinearProj, widths: &[i64]| -> bool {
            match first {
                LinearProj::Quantized(packed) => kquant_rows_merge(packed, widths),
                LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => false,
            }
        };
        let mut pending_eval: Vec<MxArray> = Vec::new();
        for layer in &mut self.layers {
            let attention = &mut layer.attention;
            let q_rows = attention.num_heads * attention.head_dim;
            let kv_rows = attention.num_kv_heads * attention.head_dim;
            if merge_rows(&attention.q_proj, &[q_rows, kv_rows])
                && let Some(qkv) = LinearProj::concat_rows_slice(
                    &[&attention.q_proj, &attention.k_proj, &attention.v_proj],
                    &mut pending_eval,
                )?
            {
                attention.q_proj = qkv.slice_rows(0, q_rows)?;
                attention.k_proj = qkv.slice_rows(q_rows, q_rows + kv_rows)?;
                attention.v_proj = qkv.slice_rows(q_rows + kv_rows, q_rows + 2 * kv_rows)?;
                attention.qkv_proj = Some(qkv);
            }
            let mlp = &mut layer.mlp;
            let split = self.config.intermediate_size as i64;
            if merge_rows(&mlp.gate_proj, &[split])
                && let Some(gate_up) = mlp
                    .gate_proj
                    .concat_rows_deferred(&mlp.up_proj, &mut pending_eval)?
            {
                mlp.gate_proj = gate_up.slice_rows(0, split)?;
                mlp.up_proj = gate_up.slice_rows(split, 2 * split)?;
                mlp.gate_up = Some((gate_up, split));
            }
        }
        let merged_context_kv = if let Some(first) = self.layers.first() {
            let kv_rows = first.attention.num_kv_heads * first.attention.head_dim;
            if merge_rows(&first.attention.k_proj, &[kv_rows]) {
                let mut kv_projs: Vec<&LinearProj> = Vec::with_capacity(self.layers.len() * 2);
                for layer in &self.layers {
                    kv_projs.push(&layer.attention.k_proj);
                    kv_projs.push(&layer.attention.v_proj);
                }
                LinearProj::concat_rows_slice(&kv_projs, &mut pending_eval)?
            } else {
                None
            }
        } else {
            None
        };
        if !pending_eval.is_empty() {
            let refs: Vec<&MxArray> = pending_eval.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "dflash2_merge_projections")?;
        }
        if let Some(LinearProj::Quantized(packed)) = &merged_context_kv {
            let mut extra = [
                Some(packed.get_weight()),
                Some(packed.get_scales()),
                packed.get_biases(),
                packed.outer_scale(),
            ]
            .into_iter()
            .flatten()
            .map(|a| a.nbytes() as u64)
            .sum::<u64>();
            if let Some((seg_s, seg_e)) = packed.nvfp4_seg_scales_arrays() {
                extra = extra
                    .saturating_add(seg_s.nbytes() as u64)
                    .saturating_add(seg_e.nbytes() as u64);
            }
            self.weight_bytes = self.weight_bytes.saturating_add(extra);
        }
        self.context_kv = merged_context_kv;
        Ok(())
    }

    /// Row heights the merged projections serve: a decode block (anchor +
    /// proposals), the heights the merges were made for. Taller (prefill)
    /// inputs take the separate projections, whose GEMM split-K then follows
    /// each projection's own width.
    #[cfg(not(feature = "test-hooks"))]
    fn merged_rows(&self) -> i64 {
        self.config.block_size as i64 + 1
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn merged_rows(&self) -> i64 {
        self.config.block_size as i64 + 1
    }

    /// The accepted rows' draft K/V for every layer: `(keys, values)` per
    /// layer as `[B, HK, T, D]`, keys normed and roped at `base + t`. With
    /// the merged projection this is one quantized matmul, one k_norm per
    /// layer and one RoPE over all layers' heads; otherwise per layer.
    #[cfg(not(feature = "test-hooks"))]
    fn project_context(
        &self,
        fused_context: &MxArray,
        base: i32,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        self.project_context_inner(fused_context, base)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn project_context(
        &self,
        fused_context: &MxArray,
        base: i32,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        self.project_context_inner(fused_context, base)
    }

    fn project_context_inner(
        &self,
        fused_context: &MxArray,
        base: i32,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        self.project_context_rows(fused_context, base, None)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn project_context_rows(
        &self,
        fused_context: &MxArray,
        base: i32,
        retained_rows: Option<i64>,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        self.project_context_rows_inner(fused_context, base, retained_rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn project_context_rows(
        &self,
        fused_context: &MxArray,
        base: i32,
        retained_rows: Option<i64>,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        self.project_context_rows_inner(fused_context, base, retained_rows)
    }

    fn project_context_rows_inner(
        &self,
        fused_context: &MxArray,
        base: i32,
        retained_rows: Option<i64>,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        if retained_rows.is_none() {
            match self.project_context_compiled_metal(fused_context, base) {
                Ok(Some(kv)) => return Ok(kv),
                Ok(None) => {}
                Err(_) => {
                    self.compiled.disabled.store(true, Ordering::Relaxed);
                }
            }
        }
        let Some(context_kv) = self.context_kv.as_ref().filter(|_| {
            fused_context
                .shape_at(1)
                .is_ok_and(|rows| rows <= self.merged_rows())
        }) else {
            return self
                .layers
                .iter()
                .map(|layer| {
                    if retained_rows.is_some() {
                        layer
                            .attention
                            .project_context_rows(fused_context, base, retained_rows)
                    } else {
                        layer.attention.project_context(fused_context, base)
                    }
                })
                .collect();
        };
        let Some(first) = self.layers.first() else {
            return Ok(Vec::new());
        };
        let kv_width = first.attention.num_kv_heads * first.attention.head_dim;
        let bounds = (1..2 * self.layers.len() as i64)
            .map(|i| i * kv_width)
            .collect::<Vec<_>>();
        let parts = context_kv
            .forward(fused_context)?
            .split_sections(&bounds, -1)?;
        let mut keys = Vec::with_capacity(self.layers.len());
        let mut values = Vec::with_capacity(self.layers.len());
        for (layer, pair) in self.layers.iter().zip(parts.as_chunks::<2>().0) {
            let attention = &layer.attention;
            let key_prefix = retained_rows
                .map(|rows| pair[0].slice_axis(1, 0, rows))
                .transpose()?;
            let key_rows = key_prefix.as_ref().unwrap_or(&pair[0]);
            let normed = attention.k_norm.forward(&key_rows.reshape(&[
                key_rows.shape_at(0)?,
                key_rows.shape_at(1)?,
                attention.num_kv_heads,
                attention.head_dim,
            ])?)?;
            keys.push(normed.transpose(Some(&[0, 2, 1, 3]))?);
            let value_prefix = retained_rows
                .map(|rows| pair[1].slice_axis(1, 0, rows))
                .transpose()?;
            values.push(attention.finish_values(value_prefix.as_ref().unwrap_or(&pair[1]))?);
        }
        let roped = first.attention.rope.forward(
            &MxArray::concatenate_many(keys.iter().collect(), Some(1))?,
            Some(base),
        )?;
        let head_bounds = (1..self.layers.len() as i64)
            .map(|i| i * first.attention.num_kv_heads)
            .collect::<Vec<_>>();
        Ok(roped
            .split_sections(&head_bounds, 1)?
            .into_iter()
            .zip(values)
            .collect())
    }

    /// Append `[1, keep, H]` fused context rows into `cache` at `base`,
    /// projecting every layer's K/V and storing all layers' ring slots in
    /// ONE batched `mlx_kv_store_rows` GPU dispatch when eligible (collapsing
    /// `num_layers` separate `KvStoreRows` dispatches into 1 on Metal / CUDA;
    /// 2 dispatches on a wraparound cycle straddling `slots`), falling back
    /// seamlessly to [`DFlash2ContextCache::append`] on first-append ring
    /// allocation, single-layer models, CPU, or unsupported geometries.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn append_context_batched_store(
        &self,
        cache: &mut DFlash2ContextCache,
        fused_context: &MxArray,
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        self.append_context_batched_store_inner(cache, fused_context, base, token_ids)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn append_context_batched_store(
        &self,
        cache: &mut DFlash2ContextCache,
        fused_context: &MxArray,
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        self.append_context_batched_store_inner(cache, fused_context, base, token_ids)
    }

    fn append_context_batched_store_inner(
        &self,
        cache: &mut DFlash2ContextCache,
        fused_context: &MxArray,
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        if base != cache.logical_len {
            return Err(Error::from_reason(format!(
                "DFlash2 context append starts at {base}, expected {}",
                cache.logical_len
            )));
        }
        if usize::try_from(cache.logical_len).ok() != Some(cache.token_history.len()) {
            return Err(Error::from_reason(format!(
                "DFlash2 context provenance length {} does not match logical length {}",
                cache.token_history.len(),
                cache.logical_len
            )));
        }
        let rows = fused_context.shape_at(1)?;
        if rows as usize != token_ids.len() {
            return Err(Error::from_reason(format!(
                "DFlash2 context append has {rows} hidden rows for {} token ids",
                token_ids.len()
            )));
        }
        let num_layers = cache.layers.len();
        if num_layers != self.layers.len() {
            return Err(Error::from_reason(format!(
                "DFlash2 context append projected {} layers for {} windows",
                self.layers.len(),
                num_layers
            )));
        }
        let next = cache
            .logical_len
            .checked_add(i32::try_from(token_ids.len()).map_err(|_| {
                Error::from_reason(format!(
                    "DFlash2 context append row count {} exceeds i32",
                    token_ids.len()
                ))
            })?)
            .ok_or_else(|| Error::from_reason("DFlash2 context length overflow"))?;

        let base_i64 = i64::from(base);
        let window_rows = (self.config.sliding_window as i64).max(2) - 1;
        let can_batch_pre = num_layers >= 2
            && num_layers * 2 <= 256
            && rows > 0
            && rows < window_rows
            && base_i64 >= 0
            && unsafe { sys::mlx_kv_store_batched_available() }
            && cache.layers.iter().all(|w| {
                let slots = w.slots();
                w.keys.is_some()
                    && w.values.is_some()
                    && w.end == base_i64
                    && slots > window_rows
                    && i32::try_from(base_i64 % slots).is_ok()
            });
        if !can_batch_pre {
            return cache.append(self, fused_context, base, token_ids);
        }

        let kv = self.project_context(fused_context, base)?;
        if kv.len() != num_layers {
            return Err(Error::from_reason(format!(
                "DFlash2 context append projected {} layers for {} windows",
                kv.len(),
                num_layers
            )));
        }

        // Verify exact buffer geometry, dtypes, and ring bounds before calling
        // `mlx_kv_store_rows` so contract mismatches fall back cleanly without
        // stderr noise or partial mutation.
        let mut layer_plans = Vec::with_capacity(num_layers);
        let mut shapes_ok = true;
        for (w, (k, v)) in cache.layers.iter().zip(kv.iter()) {
            let (Some(bk), Some(bv)) = (&w.keys, &w.values) else {
                shapes_ok = false;
                break;
            };
            let bk_shape = bk.shape()?;
            let bv_shape = bv.shape()?;
            let k_shape = k.shape()?;
            let v_shape = v.shape()?;
            if bk_shape.len() != 4
                || bv_shape.len() != 4
                || k_shape.len() != 4
                || v_shape.len() != 4
                || bk.dtype()? != k.dtype()?
                || bv.dtype()? != v.dtype()?
                || bk_shape[0] != k_shape[0]
                || bk_shape[1] != k_shape[1]
                || bk_shape[3] != k_shape[3]
                || bv_shape[0] != v_shape[0]
                || bv_shape[1] != v_shape[1]
                || bv_shape[3] != v_shape[3]
                || k_shape[2] != rows
                || v_shape[2] != rows
            {
                shapes_ok = false;
                break;
            }
            let slots = w.slots();
            let slot = base_i64 % slots;
            let first = rows.min(slots - slot);
            let second = rows - first;
            if slot + first > bk_shape[2]
                || slot + first > bv_shape[2]
                || second > bk_shape[2]
                || second > bv_shape[2]
            {
                shapes_ok = false;
                break;
            }
            layer_plans.push((slot as i32, first, second));
        }
        if !shapes_ok {
            return cache.append(self, fused_context, base, token_ids);
        }

        // Segment 1: store `[slot, slot + first)` across ALL layers in ONE
        // `mlx_kv_store_rows` GPU table dispatch (`2 * num_layers` tensors).
        let n_tensors = num_layers * 2;
        let mut seg1_keepalive: Vec<MxArray> = Vec::new();
        let mut dst_ptrs: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_tensors);
        let mut src_ptrs: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_tensors);
        let mut offsets: Vec<i32> = Vec::with_capacity(n_tensors);
        let mut out_ptrs: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); n_tensors];

        for ((w, (k, v)), &(slot, first, _)) in
            cache.layers.iter().zip(kv.iter()).zip(layer_plans.iter())
        {
            let (Some(bk), Some(bv)) = (&w.keys, &w.values) else {
                return cache.append(self, fused_context, base, token_ids);
            };
            dst_ptrs.push(bk.as_raw_ptr());
            dst_ptrs.push(bv.as_raw_ptr());
            if first == rows {
                src_ptrs.push(k.as_raw_ptr());
                src_ptrs.push(v.as_raw_ptr());
            } else {
                let k1 = k.slice_axis(2, 0, first)?;
                let v1 = v.slice_axis(2, 0, first)?;
                src_ptrs.push(k1.as_raw_ptr());
                src_ptrs.push(v1.as_raw_ptr());
                seg1_keepalive.push(k1);
                seg1_keepalive.push(v1);
            }
            offsets.push(slot);
            offsets.push(slot);
        }

        let ok1 = unsafe {
            sys::mlx_kv_store_rows(
                n_tensors as i32,
                dst_ptrs.as_ptr(),
                src_ptrs.as_ptr(),
                offsets.as_ptr(),
                out_ptrs.as_mut_ptr(),
            )
        };
        drop(seg1_keepalive);
        if !ok1 || out_ptrs.iter().any(|p| p.is_null()) {
            for ptr in out_ptrs {
                if !ptr.is_null() {
                    let _ = MxArray::from_handle(ptr, "dflash2_batched_store_cleanup");
                }
            }
            return cache.append(self, fused_context, base, token_ids);
        }

        let mut updated: Vec<(MxArray, MxArray)> = Vec::with_capacity(num_layers);
        for pair in out_ptrs.as_chunks::<2>().0 {
            updated.push((
                MxArray::from_handle(pair[0], "dflash2_batched_store:keys")?,
                MxArray::from_handle(pair[1], "dflash2_batched_store:values")?,
            ));
        }

        // Segment 2 (wraparound only): store `[0, second)` across wrapping
        // layers in ONE second `mlx_kv_store_rows` dispatch.
        let wrap_layers: Vec<(usize, i64)> = layer_plans
            .iter()
            .enumerate()
            .filter_map(|(idx, &(_, first, second))| (second > 0).then_some((idx, first)))
            .collect();
        if !wrap_layers.is_empty() {
            let n_wrap = wrap_layers.len() * 2;
            let mut seg2_keepalive: Vec<MxArray> = Vec::with_capacity(n_wrap);
            let mut dst2: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_wrap);
            let mut src2: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_wrap);
            let offsets2: Vec<i32> = vec![0; n_wrap];
            let mut out2: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); n_wrap];

            for &(layer_idx, first) in &wrap_layers {
                dst2.push(updated[layer_idx].0.as_raw_ptr());
                dst2.push(updated[layer_idx].1.as_raw_ptr());
                let k2 = kv[layer_idx].0.slice_axis(2, first, rows)?;
                let v2 = kv[layer_idx].1.slice_axis(2, first, rows)?;
                src2.push(k2.as_raw_ptr());
                src2.push(v2.as_raw_ptr());
                seg2_keepalive.push(k2);
                seg2_keepalive.push(v2);
            }
            let ok2 = unsafe {
                sys::mlx_kv_store_rows(
                    n_wrap as i32,
                    dst2.as_ptr(),
                    src2.as_ptr(),
                    offsets2.as_ptr(),
                    out2.as_mut_ptr(),
                )
            };
            drop(seg2_keepalive);
            if !ok2 || out2.iter().any(|p| p.is_null()) {
                for ptr in out2 {
                    if !ptr.is_null() {
                        let _ = MxArray::from_handle(ptr, "dflash2_batched_store_wrap_cleanup");
                    }
                }
                return cache.append(self, fused_context, base, token_ids);
            }
            for (&(layer_idx, _), pair) in wrap_layers.iter().zip(out2.as_chunks::<2>().0) {
                updated[layer_idx] = (
                    MxArray::from_handle(pair[0], "dflash2_batched_store_wrap:keys")?,
                    MxArray::from_handle(pair[1], "dflash2_batched_store_wrap:values")?,
                );
            }
        }

        // Adopt every updated ring handle and advance metadata atomically.
        for (window, (new_k, new_v)) in cache.layers.iter_mut().zip(updated) {
            window.keys = Some(new_k);
            window.values = Some(new_v);
            window.end = base_i64 + rows;
            window.start = window.start.max(window.end - window_rows);
        }
        cache.logical_len = next;
        #[cfg(feature = "test-hooks")]
        {
            cache.kv_end = next;
        }
        cache.token_history.extend_from_slice(token_ids);
        cache.observe_tokens(token_ids);
        cache.pre_propose_handles = None;
        Ok(())
    }

    /// Store pre-projected `(k, v)` layers for one lane into `cache` at `base`,
    /// collapsing all `num_layers` writes into ONE batched `mlx_kv_store_rows`
    /// GPU dispatch when eligible (2 on wraparound), else falling back cleanly
    /// to per-layer `window.append`.
    fn store_projected_kv_single(
        &self,
        cache: &mut DFlash2ContextCache,
        kv: Vec<(MxArray, MxArray)>,
        base: i32,
        rows: i64,
        token_ids: &[u32],
    ) -> Result<()> {
        let num_layers = cache.layers.len();
        if kv.len() != num_layers {
            return Err(Error::from_reason(format!(
                "DFlash2 context append projected {} layers for {} windows",
                kv.len(),
                num_layers
            )));
        }
        let next = cache
            .logical_len
            .checked_add(i32::try_from(token_ids.len()).map_err(|_| {
                Error::from_reason(format!(
                    "DFlash2 context append row count {} exceeds i32",
                    token_ids.len()
                ))
            })?)
            .ok_or_else(|| Error::from_reason("DFlash2 context length overflow"))?;
        let base_i64 = i64::from(base);
        let window_rows = (self.config.sliding_window as i64).max(2) - 1;
        let can_batch_pre = num_layers >= 2
            && num_layers * 2 <= 256
            && rows > 0
            && rows < window_rows
            && base_i64 >= 0
            && unsafe { sys::mlx_kv_store_batched_available() }
            && cache.layers.iter().all(|w| {
                let slots = w.slots();
                w.keys.is_some()
                    && w.values.is_some()
                    && w.end == base_i64
                    && slots > window_rows
                    && i32::try_from(base_i64 % slots).is_ok()
            });
        if can_batch_pre {
            let mut layer_plans = Vec::with_capacity(num_layers);
            let mut shapes_ok = true;
            for (w, (k, v)) in cache.layers.iter().zip(kv.iter()) {
                let (Some(bk), Some(bv)) = (&w.keys, &w.values) else {
                    shapes_ok = false;
                    break;
                };
                let bk_shape = bk.shape()?;
                let bv_shape = bv.shape()?;
                let k_shape = k.shape()?;
                let v_shape = v.shape()?;
                if bk_shape.len() != 4
                    || bv_shape.len() != 4
                    || k_shape.len() != 4
                    || v_shape.len() != 4
                    || bk.dtype()? != k.dtype()?
                    || bv.dtype()? != v.dtype()?
                    || bk_shape[0] != k_shape[0]
                    || bk_shape[1] != k_shape[1]
                    || bk_shape[3] != k_shape[3]
                    || bv_shape[0] != v_shape[0]
                    || bv_shape[1] != v_shape[1]
                    || bv_shape[3] != v_shape[3]
                    || k_shape[2] != rows
                    || v_shape[2] != rows
                {
                    shapes_ok = false;
                    break;
                }
                let slots = w.slots();
                let slot = base_i64 % slots;
                let first = rows.min(slots - slot);
                let second = rows - first;
                if slot + first > bk_shape[2]
                    || slot + first > bv_shape[2]
                    || second > bk_shape[2]
                    || second > bv_shape[2]
                {
                    shapes_ok = false;
                    break;
                }
                layer_plans.push((slot as i32, first, second));
            }
            if shapes_ok {
                let n_tensors = num_layers * 2;
                let mut seg1_keepalive: Vec<MxArray> = Vec::new();
                let mut dst_ptrs: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_tensors);
                let mut src_ptrs: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_tensors);
                let mut offsets: Vec<i32> = Vec::with_capacity(n_tensors);
                let mut out_ptrs: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); n_tensors];

                let mut prepared_ok = true;
                for ((w, (k, v)), &(slot, first, _)) in
                    cache.layers.iter().zip(kv.iter()).zip(layer_plans.iter())
                {
                    let (Some(bk), Some(bv)) = (&w.keys, &w.values) else {
                        prepared_ok = false;
                        break;
                    };
                    dst_ptrs.push(bk.as_raw_ptr());
                    dst_ptrs.push(bv.as_raw_ptr());
                    if first == rows {
                        src_ptrs.push(k.as_raw_ptr());
                        src_ptrs.push(v.as_raw_ptr());
                    } else {
                        let k1 = k.slice_axis(2, 0, first)?;
                        let v1 = v.slice_axis(2, 0, first)?;
                        src_ptrs.push(k1.as_raw_ptr());
                        src_ptrs.push(v1.as_raw_ptr());
                        seg1_keepalive.push(k1);
                        seg1_keepalive.push(v1);
                    }
                    offsets.push(slot);
                    offsets.push(slot);
                }

                if prepared_ok {
                    let ok1 = unsafe {
                        sys::mlx_kv_store_rows(
                            n_tensors as i32,
                            dst_ptrs.as_ptr(),
                            src_ptrs.as_ptr(),
                            offsets.as_ptr(),
                            out_ptrs.as_mut_ptr(),
                        )
                    };
                    drop(seg1_keepalive);
                    if ok1 && out_ptrs.iter().all(|p| !p.is_null()) {
                        let mut updated: Vec<(MxArray, MxArray)> = Vec::with_capacity(num_layers);
                        for pair in out_ptrs.as_chunks::<2>().0 {
                            updated.push((
                                MxArray::from_handle(pair[0], "dflash2_batched_store:keys")?,
                                MxArray::from_handle(pair[1], "dflash2_batched_store:values")?,
                            ));
                        }
                        let wrap_layers: Vec<(usize, i64)> = layer_plans
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, &(_, first, second))| {
                                (second > 0).then_some((idx, first))
                            })
                            .collect();
                        let mut wrap_ok = true;
                        if !wrap_layers.is_empty() {
                            let n_wrap = wrap_layers.len() * 2;
                            let mut seg2_keepalive: Vec<MxArray> = Vec::with_capacity(n_wrap);
                            let mut dst2: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_wrap);
                            let mut src2: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_wrap);
                            let offsets2: Vec<i32> = vec![0; n_wrap];
                            let mut out2: Vec<*mut sys::mlx_array> =
                                vec![std::ptr::null_mut(); n_wrap];
                            for &(layer_idx, first) in &wrap_layers {
                                dst2.push(updated[layer_idx].0.as_raw_ptr());
                                dst2.push(updated[layer_idx].1.as_raw_ptr());
                                let k2 = kv[layer_idx].0.slice_axis(2, first, rows)?;
                                let v2 = kv[layer_idx].1.slice_axis(2, first, rows)?;
                                src2.push(k2.as_raw_ptr());
                                src2.push(v2.as_raw_ptr());
                                seg2_keepalive.push(k2);
                                seg2_keepalive.push(v2);
                            }
                            let ok2 = unsafe {
                                sys::mlx_kv_store_rows(
                                    n_wrap as i32,
                                    dst2.as_ptr(),
                                    src2.as_ptr(),
                                    offsets2.as_ptr(),
                                    out2.as_mut_ptr(),
                                )
                            };
                            drop(seg2_keepalive);
                            if ok2 && out2.iter().all(|p| !p.is_null()) {
                                for (&(layer_idx, _), pair) in
                                    wrap_layers.iter().zip(out2.as_chunks::<2>().0)
                                {
                                    updated[layer_idx] = (
                                        MxArray::from_handle(
                                            pair[0],
                                            "dflash2_batched_store_wrap:keys",
                                        )?,
                                        MxArray::from_handle(
                                            pair[1],
                                            "dflash2_batched_store_wrap:values",
                                        )?,
                                    );
                                }
                            } else {
                                for ptr in out2 {
                                    if !ptr.is_null() {
                                        let _ = MxArray::from_handle(
                                            ptr,
                                            "dflash2_batched_store_wrap_cleanup",
                                        );
                                    }
                                }
                                wrap_ok = false;
                            }
                        }
                        if wrap_ok {
                            for (window, (new_k, new_v)) in cache.layers.iter_mut().zip(updated) {
                                window.keys = Some(new_k);
                                window.values = Some(new_v);
                                window.end = base_i64 + rows;
                                window.start = window.start.max(window.end - window_rows);
                            }
                            cache.logical_len = next;
                            #[cfg(feature = "test-hooks")]
                            {
                                cache.kv_end = next;
                            }
                            cache.token_history.extend_from_slice(token_ids);
                            cache.observe_tokens(token_ids);
                            cache.pre_propose_handles = None;
                            return Ok(());
                        }
                    } else {
                        for ptr in out_ptrs {
                            if !ptr.is_null() {
                                let _ = MxArray::from_handle(ptr, "dflash2_batched_store_cleanup");
                            }
                        }
                    }
                }
            }
        }

        // Per-layer fallback (first append allocation, CPU host, or non-contiguous geometry).
        for ((keys, values), window) in kv.iter().zip(cache.layers.iter_mut()) {
            window.append(base_i64, keys, values)?;
        }
        cache.logical_len = next;
        #[cfg(feature = "test-hooks")]
        {
            cache.kv_end = next;
        }
        cache.token_history.extend_from_slice(token_ids);
        cache.observe_tokens(token_ids);
        cache.pre_propose_handles = None;
        Ok(())
    }

    /// Solo fast-path: fuse raw target layer taps (`[1, keep, H]` per tap) +
    /// project all layers' context K/V via ONE shapeless Metal compiled graph
    /// when eligible (falling back to eager `fuse_context` + `project_context`),
    /// then store all layers' ring slots in ONE batched `mlx_kv_store_rows`
    /// dispatch.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn append_taps_batched_store(
        &self,
        cache: &mut DFlash2ContextCache,
        taps: &[MxArray],
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        self.append_taps_batched_store_inner(cache, taps, base, token_ids)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn append_taps_batched_store(
        &self,
        cache: &mut DFlash2ContextCache,
        taps: &[MxArray],
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        self.append_taps_batched_store_inner(cache, taps, base, token_ids)
    }

    fn append_taps_batched_store_inner(
        &self,
        cache: &mut DFlash2ContextCache,
        taps: &[MxArray],
        base: i32,
        token_ids: &[u32],
    ) -> Result<()> {
        let _ = self.append_taps_batched_store_with_fused_inner(cache, taps, base, token_ids)?;
        Ok(())
    }

    fn append_taps_batched_store_with_fused_inner(
        &self,
        cache: &mut DFlash2ContextCache,
        taps: &[MxArray],
        base: i32,
        token_ids: &[u32],
    ) -> Result<MxArray> {
        if base != cache.logical_len {
            return Err(Error::from_reason(format!(
                "DFlash2 context append starts at {base}, expected {}",
                cache.logical_len
            )));
        }
        self.validate_context_for_append(cache, token_ids.len())?;
        if taps.len() != self.config.target_layers.len() || taps.is_empty() {
            return Err(Error::from_reason(format!(
                "DFlash2 expects {} target taps, got {}",
                self.config.target_layers.len(),
                taps.len()
            )));
        }
        let rows = token_ids.len() as i64;
        for (idx, tap) in taps.iter().enumerate() {
            if tap.ndim()? != 3 || tap.shape_at(0)? != 1 || tap.shape_at(1)? != rows {
                return Err(Error::from_reason(format!(
                    "DFlash2 tap {idx} shape {:?} does not match [1, {rows}, _]",
                    tap.shape()?.as_ref()
                )));
            }
        }
        let compiled_res = match self.fuse_and_project_context_compiled_metal(taps, base) {
            Ok(res) => res,
            Err(_) => {
                self.compiled.disabled.store(true, Ordering::Relaxed);
                None
            }
        };
        let (kv, fused) = match compiled_res {
            Some(pair) => pair,
            None => {
                let fused = self.fuse_context(taps)?;
                let kv = self.project_context(&fused, base)?;
                (kv, fused)
            }
        };
        self.store_projected_kv_single(cache, kv, base, rows, token_ids)?;
        let hidden = fused.shape_at(2)?;
        let fused_bf16 = if fused.dtype()? == DType::BFloat16 {
            fused
        } else {
            fused.astype(DType::BFloat16)?
        };
        fused_bf16.reshape(&[rows, hidden])
    }

    /// Multi-lane fast-path: fuse all lanes' raw target taps + project all
    /// layers' unroped context K/V via ONE shapeless Metal compiled graph when
    /// eligible (falling back to eager `fuse_context_batched` +
    /// `project_context_batched`), apply per-lane RoPE in one slice per lane,
    /// and store ALL lanes × ALL layers in ONE batched `mlx_kv_store_rows`
    /// dispatch when eligible (collapsing `N * L` dispatches into 1).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn append_taps_batched_store_multi(
        &self,
        lane_taps: &[&[MxArray]],
        lanes: &mut [(&mut DFlash2ContextCache, &[u32])],
    ) -> Result<()> {
        let _ = self.append_taps_batched_store_multi_with_fused_inner(lane_taps, lanes)?;
        Ok(())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn append_taps_batched_store_multi(
        &self,
        lane_taps: &[&[MxArray]],
        lanes: &mut [(&mut DFlash2ContextCache, &[u32])],
    ) -> Result<()> {
        let _ = self.append_taps_batched_store_multi_with_fused_inner(lane_taps, lanes)?;
        Ok(())
    }

    /// Like [`Self::append_taps_batched_store_multi`], but also returns each
    /// lane's already-computed 2-D BF16 `[keep_i, H]` fused context rows
    /// sliced directly from the single `fused_all` tensor (zero extra `fc`
    /// matmul) so callers can feed `DraftContextWindow::store_rows` in the
    /// same graph submission.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn append_taps_batched_store_multi_with_fused(
        &self,
        lane_taps: &[&[MxArray]],
        lanes: &mut [(&mut DFlash2ContextCache, &[u32])],
    ) -> Result<Vec<MxArray>> {
        self.append_taps_batched_store_multi_with_fused_inner(lane_taps, lanes)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn append_taps_batched_store_multi_with_fused(
        &self,
        lane_taps: &[&[MxArray]],
        lanes: &mut [(&mut DFlash2ContextCache, &[u32])],
    ) -> Result<Vec<MxArray>> {
        self.append_taps_batched_store_multi_with_fused_inner(lane_taps, lanes)
    }

    fn append_taps_batched_store_multi_with_fused_inner(
        &self,
        lane_taps: &[&[MxArray]],
        lanes: &mut [(&mut DFlash2ContextCache, &[u32])],
    ) -> Result<Vec<MxArray>> {
        if lane_taps.len() != lanes.len() {
            return Err(Error::from_reason(format!(
                "DFlash2 append_taps_batched_store_multi lane_taps ({}) != lanes ({})",
                lane_taps.len(),
                lanes.len()
            )));
        }
        if lanes.is_empty() {
            return Ok(Vec::new());
        }
        let expected_taps = self.config.target_layers.len();
        if expected_taps == 0 {
            return Err(Error::from_reason(
                "DFlash2 append_taps_batched_store_multi requires target_layers > 0",
            ));
        }
        let num_lanes = lanes.len();
        let num_layers = self.layers.len();
        let mut segments = Vec::with_capacity(num_lanes);
        for (lane_idx, (taps, (cache, token_ids))) in lane_taps.iter().zip(lanes.iter()).enumerate()
        {
            self.validate_context_for_append(cache, token_ids.len())?;
            if taps.len() != expected_taps {
                return Err(Error::from_reason(format!(
                    "DFlash2 append_taps_batched_store_multi lane {lane_idx} expects {expected_taps} target taps, got {}",
                    taps.len()
                )));
            }
            let keep = token_ids.len() as i64;
            for tap in *taps {
                if tap.ndim()? != 3 || tap.shape_at(0)? != 1 || tap.shape_at(1)? != keep {
                    return Err(Error::from_reason(format!(
                        "DFlash2 append_taps_batched_store_multi lane {lane_idx} tap shape {:?} does not match [1, {keep}, _]",
                        tap.shape()?.as_ref()
                    )));
                }
            }
            segments.push((cache.logical_len, token_ids.len()));
        }

        if num_lanes == 1 {
            let (base, _) = segments[0];
            let fused = self.append_taps_batched_store_with_fused_inner(
                lanes[0].0,
                lane_taps[0],
                base,
                lanes[0].1,
            )?;
            return Ok(vec![fused]);
        }

        let mut lane_bounds = Vec::with_capacity(num_lanes.saturating_sub(1));
        let mut sum_keep = 0i64;
        for (idx, &(_, keep)) in segments.iter().enumerate() {
            sum_keep += keep as i64;
            if idx + 1 < num_lanes {
                lane_bounds.push(sum_keep);
            }
        }

        let compiled_roped =
            match self.fuse_and_project_context_compiled_batched_metal(lane_taps, &segments) {
                Ok(res) => res,
                Err(_) => {
                    self.compiled.disabled.store(true, Ordering::Relaxed);
                    None
                }
            };
        let (per_lane_kv, fused_all): (Vec<Vec<(MxArray, MxArray)>>, MxArray) =
            if let Some((outputs, fused_all)) = compiled_roped {
                let mut per_lane: Vec<Vec<(MxArray, MxArray)>> = (0..num_lanes)
                    .map(|_| Vec::with_capacity(num_layers))
                    .collect();
                for pair in outputs.as_chunks::<2>().0 {
                    let lane_ks = pair[0].split_sections(&lane_bounds, 2)?;
                    let lane_vs = pair[1].split_sections(&lane_bounds, 2)?;
                    for (lane_kv, (k, v)) in
                        per_lane.iter_mut().zip(lane_ks.into_iter().zip(lane_vs))
                    {
                        lane_kv.push((k, v));
                    }
                }
                (per_lane, fused_all)
            } else {
                let fused = self.fuse_context_batched(lane_taps)?;
                let kv = self.project_context_batched(&fused, &segments)?;
                (kv, fused)
            };

        let hidden = fused_all.shape_at(2)?;
        let fused_all_bf16 = if fused_all.dtype()? == DType::BFloat16 {
            fused_all
        } else {
            fused_all.astype(DType::BFloat16)?
        };
        let per_lane_fused = fused_all_bf16
            .reshape(&[sum_keep, hidden])?
            .split_sections(&lane_bounds, 0)?;

        // Store ALL lanes × ALL layers in ONE `mlx_kv_store_rows` GPU dispatch
        // when every lane's ring buffers are allocated and shapes match.
        let total_tensors = num_lanes.saturating_mul(num_layers).saturating_mul(2);
        let window_rows = (self.config.sliding_window as i64).max(2) - 1;
        let can_batch_multi = (2..=256).contains(&total_tensors)
            && num_layers > 0
            && unsafe { sys::mlx_kv_store_batched_available() }
            && lanes
                .iter()
                .zip(segments.iter())
                .all(|((cache, _), &(base, keep))| {
                    let rows = keep as i64;
                    let base_i64 = i64::from(base);
                    rows > 0
                        && rows < window_rows
                        && base_i64 >= 0
                        && cache.layers.iter().all(|w| {
                            let slots = w.slots();
                            w.keys.is_some()
                                && w.values.is_some()
                                && w.end == base_i64
                                && slots > window_rows
                                && i32::try_from(base_i64 % slots).is_ok()
                        })
                });
        if can_batch_multi {
            let mut plans: Vec<(usize, usize, i32, i64, i64, i64)> =
                Vec::with_capacity(num_lanes * num_layers);
            let mut shapes_ok = true;
            'check: for (lane_idx, ((cache, _), &(base, keep))) in
                lanes.iter().zip(segments.iter()).enumerate()
            {
                let rows = keep as i64;
                let base_i64 = i64::from(base);
                let kv = &per_lane_kv[lane_idx];
                if kv.len() != num_layers {
                    shapes_ok = false;
                    break 'check;
                }
                for (layer_idx, (w, (k, v))) in cache.layers.iter().zip(kv.iter()).enumerate() {
                    let (Some(bk), Some(bv)) = (&w.keys, &w.values) else {
                        shapes_ok = false;
                        break 'check;
                    };
                    let bk_shape = bk.shape()?;
                    let bv_shape = bv.shape()?;
                    let k_shape = k.shape()?;
                    let v_shape = v.shape()?;
                    if bk_shape.len() != 4
                        || bv_shape.len() != 4
                        || k_shape.len() != 4
                        || v_shape.len() != 4
                        || bk.dtype()? != k.dtype()?
                        || bv.dtype()? != v.dtype()?
                        || bk_shape[0] != k_shape[0]
                        || bk_shape[1] != k_shape[1]
                        || bk_shape[3] != k_shape[3]
                        || bv_shape[0] != v_shape[0]
                        || bv_shape[1] != v_shape[1]
                        || bv_shape[3] != v_shape[3]
                        || k_shape[2] != rows
                        || v_shape[2] != rows
                    {
                        shapes_ok = false;
                        break 'check;
                    }
                    let slots = w.slots();
                    let slot = base_i64 % slots;
                    let first = rows.min(slots - slot);
                    let second = rows - first;
                    if slot + first > bk_shape[2]
                        || slot + first > bv_shape[2]
                        || second > bk_shape[2]
                        || second > bv_shape[2]
                    {
                        shapes_ok = false;
                        break 'check;
                    }
                    plans.push((lane_idx, layer_idx, slot as i32, first, second, rows));
                }
            }
            if shapes_ok {
                let mut seg1_keepalive: Vec<MxArray> = Vec::new();
                let mut dst_ptrs: Vec<*mut sys::mlx_array> = Vec::with_capacity(total_tensors);
                let mut src_ptrs: Vec<*mut sys::mlx_array> = Vec::with_capacity(total_tensors);
                let mut offsets: Vec<i32> = Vec::with_capacity(total_tensors);
                let mut out_ptrs: Vec<*mut sys::mlx_array> =
                    vec![std::ptr::null_mut(); total_tensors];
                let mut prepared_ok = true;
                for &(lane_idx, layer_idx, slot, first, _, rows) in &plans {
                    let w = &lanes[lane_idx].0.layers[layer_idx];
                    let (Some(bk), Some(bv)) = (&w.keys, &w.values) else {
                        prepared_ok = false;
                        break;
                    };
                    let (k, v) = &per_lane_kv[lane_idx][layer_idx];
                    dst_ptrs.push(bk.as_raw_ptr());
                    dst_ptrs.push(bv.as_raw_ptr());
                    if first == rows {
                        src_ptrs.push(k.as_raw_ptr());
                        src_ptrs.push(v.as_raw_ptr());
                    } else {
                        let k1 = k.slice_axis(2, 0, first)?;
                        let v1 = v.slice_axis(2, 0, first)?;
                        src_ptrs.push(k1.as_raw_ptr());
                        src_ptrs.push(v1.as_raw_ptr());
                        seg1_keepalive.push(k1);
                        seg1_keepalive.push(v1);
                    }
                    offsets.push(slot);
                    offsets.push(slot);
                }
                if prepared_ok {
                    let ok1 = unsafe {
                        sys::mlx_kv_store_rows(
                            total_tensors as i32,
                            dst_ptrs.as_ptr(),
                            src_ptrs.as_ptr(),
                            offsets.as_ptr(),
                            out_ptrs.as_mut_ptr(),
                        )
                    };
                    drop(seg1_keepalive);
                    if ok1 && out_ptrs.iter().all(|p| !p.is_null()) {
                        let mut updated: Vec<(MxArray, MxArray)> = Vec::with_capacity(plans.len());
                        for pair in out_ptrs.as_chunks::<2>().0 {
                            updated.push((
                                MxArray::from_handle(pair[0], "dflash2_multi_batched_store:keys")?,
                                MxArray::from_handle(
                                    pair[1],
                                    "dflash2_multi_batched_store:values",
                                )?,
                            ));
                        }
                        let wrap_entries: Vec<(usize, usize, usize, i64, i64)> = plans
                            .iter()
                            .enumerate()
                            .filter_map(
                                |(plan_idx, &(lane_idx, layer_idx, _, first, second, rows))| {
                                    (second > 0)
                                        .then_some((plan_idx, lane_idx, layer_idx, first, rows))
                                },
                            )
                            .collect();
                        let mut wrap_ok = true;
                        if !wrap_entries.is_empty() {
                            let n_wrap = wrap_entries.len() * 2;
                            let mut seg2_keepalive: Vec<MxArray> = Vec::with_capacity(n_wrap);
                            let mut dst2: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_wrap);
                            let mut src2: Vec<*mut sys::mlx_array> = Vec::with_capacity(n_wrap);
                            let offsets2: Vec<i32> = vec![0; n_wrap];
                            let mut out2: Vec<*mut sys::mlx_array> =
                                vec![std::ptr::null_mut(); n_wrap];
                            for &(plan_idx, lane_idx, layer_idx, first, rows) in &wrap_entries {
                                dst2.push(updated[plan_idx].0.as_raw_ptr());
                                dst2.push(updated[plan_idx].1.as_raw_ptr());
                                let (k, v) = &per_lane_kv[lane_idx][layer_idx];
                                let k2 = k.slice_axis(2, first, rows)?;
                                let v2 = v.slice_axis(2, first, rows)?;
                                src2.push(k2.as_raw_ptr());
                                src2.push(v2.as_raw_ptr());
                                seg2_keepalive.push(k2);
                                seg2_keepalive.push(v2);
                            }
                            let ok2 = unsafe {
                                sys::mlx_kv_store_rows(
                                    n_wrap as i32,
                                    dst2.as_ptr(),
                                    src2.as_ptr(),
                                    offsets2.as_ptr(),
                                    out2.as_mut_ptr(),
                                )
                            };
                            drop(seg2_keepalive);
                            if ok2 && out2.iter().all(|p| !p.is_null()) {
                                for (&(plan_idx, ..), pair) in
                                    wrap_entries.iter().zip(out2.as_chunks::<2>().0)
                                {
                                    updated[plan_idx] = (
                                        MxArray::from_handle(
                                            pair[0],
                                            "dflash2_multi_batched_store_wrap:keys",
                                        )?,
                                        MxArray::from_handle(
                                            pair[1],
                                            "dflash2_multi_batched_store_wrap:values",
                                        )?,
                                    );
                                }
                            } else {
                                for ptr in out2 {
                                    if !ptr.is_null() {
                                        let _ = MxArray::from_handle(
                                            ptr,
                                            "dflash2_multi_batched_store_wrap_cleanup",
                                        );
                                    }
                                }
                                wrap_ok = false;
                            }
                        }
                        if wrap_ok {
                            for (&(lane_idx, layer_idx, ..), (new_k, new_v)) in
                                plans.iter().zip(updated)
                            {
                                let (base, keep) = segments[lane_idx];
                                let window = &mut lanes[lane_idx].0.layers[layer_idx];
                                window.keys = Some(new_k);
                                window.values = Some(new_v);
                                window.end = i64::from(base) + keep as i64;
                                window.start = window.start.max(window.end - window_rows);
                            }
                            for ((cache, token_ids), &(base, keep)) in
                                lanes.iter_mut().zip(segments.iter())
                            {
                                let next = base + keep as i32;
                                cache.logical_len = next;
                                #[cfg(feature = "test-hooks")]
                                {
                                    cache.kv_end = next;
                                }
                                cache.token_history.extend_from_slice(token_ids);
                                cache.observe_tokens(token_ids);
                                cache.pre_propose_handles = None;
                            }
                            return Ok(per_lane_fused);
                        }
                    } else {
                        for ptr in out_ptrs {
                            if !ptr.is_null() {
                                let _ = MxArray::from_handle(
                                    ptr,
                                    "dflash2_multi_batched_store_cleanup",
                                );
                            }
                        }
                    }
                }
            }
        }

        // Per-lane fallback (initial ring allocation, CPU host, or mixed geometry).
        for (((cache, token_ids), &(base, keep)), kv) in
            lanes.iter_mut().zip(segments.iter()).zip(per_lane_kv)
        {
            self.store_projected_kv_single(cache, kv, base, keep as i64, token_ids)?;
        }
        Ok(per_lane_fused)
    }

    /// Batched context K/V projection across `N` lanes whose kept fused context
    /// rows are concatenated along axis 1 into `fused_all` (`[1, total_keep, H]`).
    ///
    /// Runs ONE merged `context_kv` matmul across all layers when available and
    /// `total_keep <= 32` (Metal 4 NAX decode tier), else per-layer `k_proj` /
    /// `v_proj` over `[1, total_keep, H]`, applies `k_norm` once per layer, then
    /// slices each lane's `(base_i, keep_i)` segment and applies RoPE at `base_i`.
    pub(super) fn project_context_batched(
        &self,
        fused_all: &MxArray,
        segments: &[(i32, usize)],
    ) -> Result<Vec<Vec<(MxArray, MxArray)>>> {
        let num_lanes = segments.len();
        let num_layers = self.layers.len();
        if num_lanes == 0 {
            return Ok(Vec::new());
        }
        if num_layers == 0 {
            return Ok(vec![Vec::new(); num_lanes]);
        }
        let total_keep = fused_all.shape_at(1)?;
        let expected_total: i64 = segments.iter().map(|&(_, keep)| keep as i64).sum();
        if fused_all.shape_at(0)? != 1 || total_keep != expected_total {
            return Err(Error::from_reason(format!(
                "DFlash2 project_context_batched shape {:?} does not match [1, {expected_total}, _]",
                fused_all.shape()?.as_ref()
            )));
        }

        let mut normed_keys = Vec::with_capacity(num_layers);
        let mut values = Vec::with_capacity(num_layers);
        let use_merged_kv = self.context_kv.is_some() && total_keep <= 32;
        if use_merged_kv && let Some(context_kv) = self.context_kv.as_ref() {
            let first = &self.layers[0];
            let kv_width = first.attention.num_kv_heads * first.attention.head_dim;
            let bounds = (1..2 * num_layers as i64)
                .map(|i| i * kv_width)
                .collect::<Vec<_>>();
            let parts = context_kv.forward(fused_all)?.split_sections(&bounds, -1)?;
            for (layer, pair) in self.layers.iter().zip(parts.as_chunks::<2>().0) {
                let attention = &layer.attention;
                let k_normed = attention
                    .k_norm
                    .forward(&pair[0].reshape(&[
                        1,
                        total_keep,
                        attention.num_kv_heads,
                        attention.head_dim,
                    ])?)?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                normed_keys.push(k_normed);
                values.push(attention.finish_values(&pair[1])?);
            }
        } else {
            for layer in &self.layers {
                let attention = &layer.attention;
                let k_raw = attention.k_proj.forward(fused_all)?;
                let k_normed = attention
                    .k_norm
                    .forward(&k_raw.reshape(&[
                        1,
                        total_keep,
                        attention.num_kv_heads,
                        attention.head_dim,
                    ])?)?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let v_raw = attention.v_proj.forward(fused_all)?;
                normed_keys.push(k_normed);
                values.push(attention.finish_values(&v_raw)?);
            }
        }

        let mut per_lane = Vec::with_capacity(num_lanes);
        let mut off = 0i64;
        for &(base, keep) in segments {
            let end = off + keep as i64;
            let lane_kv = if use_merged_kv && num_layers > 1 {
                let first = &self.layers[0].attention;
                let mut lane_keys = Vec::with_capacity(num_layers);
                let mut lane_vals = Vec::with_capacity(num_layers);
                for layer_idx in 0..num_layers {
                    lane_keys.push(normed_keys[layer_idx].slice_axis(2, off, end)?);
                    lane_vals.push(values[layer_idx].slice_axis(2, off, end)?);
                }
                let roped = first.rope.forward(
                    &MxArray::concatenate_many(lane_keys.iter().collect(), Some(1))?,
                    Some(base),
                )?;
                let head_bounds = (1..num_layers as i64)
                    .map(|i| i * first.num_kv_heads)
                    .collect::<Vec<_>>();
                roped
                    .split_sections(&head_bounds, 1)?
                    .into_iter()
                    .zip(lane_vals)
                    .collect()
            } else {
                let mut lane_kv = Vec::with_capacity(num_layers);
                for (layer_idx, layer) in self.layers.iter().enumerate() {
                    let k_i = normed_keys[layer_idx].slice_axis(2, off, end)?;
                    let v_i = values[layer_idx].slice_axis(2, off, end)?;
                    let k_roped = layer.attention.rope.forward(&k_i, Some(base))?;
                    lane_kv.push((k_roped, v_i));
                }
                lane_kv
            };
            per_lane.push(lane_kv);
            off = end;
        }
        Ok(per_lane)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_hidden(
        &self,
        target_embedding: &Embedding,
        block_ids: &MxArray,
        query_base: i32,
        context: &mut DFlash2ContextCache,
    ) -> Result<MxArray> {
        let embedded = self.splice_mask_embedding(&target_embedding.forward(block_ids)?)?;
        self.forward_embedded(&embedded, query_base, context)
    }

    /// The draft layers and final norm over a block's embedded rows
    /// `[1, rows, hidden]`.
    #[cfg(not(feature = "test-hooks"))]
    fn forward_embedded(
        &self,
        embedded: &MxArray,
        query_base: i32,
        context: &mut DFlash2ContextCache,
    ) -> Result<MxArray> {
        self.forward_embedded_inner(embedded, query_base, context)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_embedded(
        &self,
        embedded: &MxArray,
        query_base: i32,
        context: &mut DFlash2ContextCache,
    ) -> Result<MxArray> {
        self.forward_embedded_inner(embedded, query_base, context)
    }

    fn forward_embedded_inner(
        &self,
        embedded: &MxArray,
        query_base: i32,
        context: &mut DFlash2ContextCache,
    ) -> Result<MxArray> {
        let mut pending: Option<DraftLayerOutput> = None;
        let DFlash2ContextCache {
            layers: windows,
            mask_memo,
            ..
        } = context;
        // Every layer's window holds the same rows, so one mask serves all.
        let mask = match windows.first() {
            Some(window) => window.block_mask(
                mask_memo,
                query_base,
                embedded.shape_at(1)?,
                self.config.sliding_window as i64,
                self.config.is_causal,
            )?,
            None => None,
        };
        // Hoist RoPE offsets ONCE before the draft layer loop (1 upload instead of N_layers).
        let batch = embedded.shape_at(0)?;
        let offsets = MxArray::from_int32(&vec![query_base; batch as usize], &[batch])?;
        for (layer, window) in self.layers.iter().zip(windows.iter_mut()) {
            let input = match &pending {
                Some(output) => output.as_input(),
                None => DraftResidual::Hidden(embedded),
            };
            let next = layer.forward_with_offsets(
                input,
                window,
                &offsets,
                mask.as_ref(),
                self.merged_rows(),
            )?;
            pending = Some(next);
        }
        match &pending {
            Some(output) => Ok(output.hidden_and_normalized(&self.norm)?.1),
            None => self.norm.forward(embedded),
        }
    }

    /// Batched multi-lane draft transformer and final norm over `[N, rows, hidden]`
    /// embedded blocks with independent per-lane [`DFlash2ContextCache`]s.
    #[cfg(not(feature = "test-hooks"))]
    fn forward_embedded_batched(
        &self,
        embedded: &MxArray,
        contexts: &mut [&mut DFlash2ContextCache],
    ) -> Result<MxArray> {
        self.forward_embedded_batched_inner(embedded, contexts)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_embedded_batched(
        &self,
        embedded: &MxArray,
        contexts: &mut [&mut DFlash2ContextCache],
    ) -> Result<MxArray> {
        self.forward_embedded_batched_inner(embedded, contexts)
    }

    fn forward_embedded_batched_inner(
        &self,
        embedded: &MxArray,
        contexts: &mut [&mut DFlash2ContextCache],
    ) -> Result<MxArray> {
        let n = contexts.len();
        if embedded.shape_at(0)? as usize != n {
            return Err(Error::from_reason(format!(
                "DFlash2 forward_embedded_batched batch {} != contexts len {n}",
                embedded.shape_at(0)?
            )));
        }
        let num_layers = self.layers.len();
        let seq_len = embedded.shape_at(1)?;
        let mut query_bases = Vec::with_capacity(n);
        let mut masks = Vec::with_capacity(n);
        for ctx in contexts.iter_mut() {
            if ctx.layers.len() != num_layers {
                return Err(Error::from_reason(format!(
                    "DFlash2 context layer count {} != model layers {num_layers}",
                    ctx.layers.len()
                )));
            }
            let query_base = ctx.logical_len;
            query_bases.push(query_base);
            let DFlash2ContextCache {
                layers: windows,
                mask_memo,
                ..
            } = &mut **ctx;
            let mask = match windows.first() {
                Some(window) => window.block_mask(
                    mask_memo,
                    query_base,
                    seq_len,
                    self.config.sliding_window as i64,
                    self.config.is_causal,
                )?,
                None => None,
            };
            masks.push(mask);
        }
        let offsets = MxArray::from_int32(&query_bases, &[n as i64])?;
        let mut pending: Option<DraftLayerOutput> = None;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let mut layer_windows = contexts
                .iter_mut()
                .map(|ctx| &mut ctx.layers[layer_idx])
                .collect::<Vec<_>>();
            let input = match &pending {
                Some(output) => output.as_input(),
                None => DraftResidual::Hidden(embedded),
            };
            let next = layer.forward_batched(
                input,
                &mut layer_windows,
                &offsets,
                &masks,
                self.merged_rows(),
            )?;
            pending = Some(next);
        }
        match &pending {
            Some(output) => Ok(output.hidden_and_normalized(&self.norm)?.1),
            None => self.norm.forward(embedded),
        }
    }

    /// Attempt fused zero-DRAM `q4k@t64` draft `lm_head` + ascending top-K on
    /// `draft_hidden` (`[B, L, H]` proposal rows only, skipping anchor row 0).
    /// Returns `Ok(None)` whenever a spanned/custom `draft_head` is active or
    /// the target `lm_head` is off-contract.
    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn try_fused_q4k_draft_topk(
        &self,
        target_lm_head: Option<EmbeddedLmHead<'_>>,
        draft_head: Option<&spanned_head::ResolvedDraftHead>,
        draft_hidden: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        self.try_fused_q4k_draft_topk_inner(target_lm_head, draft_head, draft_hidden)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_fused_q4k_draft_topk(
        &self,
        target_lm_head: Option<EmbeddedLmHead<'_>>,
        draft_head: Option<&spanned_head::ResolvedDraftHead>,
        draft_hidden: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        self.try_fused_q4k_draft_topk_inner(target_lm_head, draft_head, draft_hidden)
    }

    fn try_fused_q4k_draft_topk_inner(
        &self,
        target_lm_head: Option<EmbeddedLmHead<'_>>,
        draft_head: Option<&spanned_head::ResolvedDraftHead>,
        draft_hidden: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        if draft_head.is_some() {
            return Ok(None);
        }
        let Some(head) = target_lm_head else {
            return Ok(None);
        };
        head.try_q4k_head_topk(
            draft_hidden,
            self.selector.effective_valid_vocab_size(),
            self.selector.top_k,
        )
    }

    /// Run DFlash2 draft + selector and return the unevaluated device-resident
    /// candidate IDs (`[1, L, K]` Int32) and predecessor-conditioned transition
    /// scores (`[L, K, K]` Float32) without host sync.
    ///
    /// On the first compiled-eligible cycle, performs a one-time eval before
    /// setting `compiled.prepared = true` (mirroring [`Self::propose_with`]).
    pub(crate) fn propose_tree_lattice_arrays(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        self.propose_tree_lattice_arrays_inner(
            target_embedding,
            target_lm_head,
            context,
            anchor,
            max_len,
            true,
        )
    }

    /// Graph-only counterpart to [`Self::propose_tree_lattice_arrays`] for
    /// single-CB merged `MetalDecodeAhead`: never runs hidden synchronous
    /// `MxArray::eval_arrays` warmup (nor synchronous draft-head cache builds)
    /// during graph construction, so deferred target commits and
    /// `pre_propose_handles` rollback stay strictly sound until the caller's
    /// single merged `async_eval` submission.
    pub(crate) fn propose_tree_lattice_arrays_graph_only(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        self.propose_tree_lattice_arrays_inner(
            target_embedding,
            target_lm_head,
            context,
            anchor,
            max_len,
            false,
        )
    }

    fn propose_tree_lattice_arrays_inner(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
        allow_warmup_eval: bool,
    ) -> Result<(MxArray, MxArray)> {
        if max_len == 0 {
            return Err(Error::from_reason(
                "DFlash2 propose_tree_lattice_arrays requires max_len > 0",
            ));
        }
        context.observe_token(anchor);
        let ids = parallel_query_ids(anchor, self.config.mask_token_id, max_len);
        let block = MxArray::from_int32(&ids, &[1, ids.len() as i64])?;
        let draft_head = self.resolve_draft_head_with_mode(
            target_lm_head.map(EmbeddedLmHead::Proj),
            self.context_wide_vocab(context, anchor),
            allow_warmup_eval,
        )?;
        let compile = max_len == self.config.block_size
            && unsafe { sys::mlx_default_device() } == 1
            && self.execution_policy.compile_draft();
        let compiled_pair = if compile && self.compiled.prepared.load(Ordering::Relaxed) {
            match self.propose_tree_lattice_compiled(
                target_embedding,
                target_lm_head,
                draft_head.as_ref(),
                context,
                &block,
            ) {
                Ok(pair) => pair,
                Err(error) => {
                    self.compiled.disabled.store(true, Ordering::Relaxed);
                    return Err(error);
                }
            }
        } else {
            None
        };
        let (candidates, scores) = if let Some(pair) = compiled_pair {
            pair
        } else {
            let query_base = context.logical_len;
            let embedded = self.apply_mask_embedding(target_embedding.forward(&block)?)?;
            let hidden = self.forward_embedded(&embedded, query_base, context)?;
            let rows = max_len as i64 + 1;
            let draft_hidden = hidden.slice_axis(1, 1, rows)?;
            let anchor_ids = MxArray::from_int32(&[anchor as i32], &[1])?;
            if let Some((topk_ids, topk_vals)) = self.try_fused_q4k_draft_topk(
                target_lm_head.map(EmbeddedLmHead::Proj),
                draft_head.as_ref(),
                &draft_hidden,
            )? {
                self.selector.select_lattice_arrays_from_topk(
                    &draft_hidden,
                    topk_ids,
                    topk_vals,
                    &anchor_ids,
                    None,
                    Some(DType::Float32),
                )?
            } else {
                let (draft_logits, spanned_layout) = if let Some(head) = draft_head.as_ref() {
                    (
                        head.forward_proposal_logits(&hidden, &draft_hidden, 1, rows)?,
                        head.spanned_layout(),
                    )
                } else if self.compiled.project_proposals_only
                    || crate::accelerator::cuda_ops_available()
                {
                    let draft_logits = match target_lm_head {
                        Some(head) => head.forward_logits(&draft_hidden)?,
                        None => target_embedding.as_linear(&draft_hidden)?,
                    };
                    (draft_logits, None)
                } else {
                    let logits = match target_lm_head {
                        Some(head) => head.forward_logits(&hidden)?,
                        None => target_embedding.as_linear(&hidden)?,
                    };
                    (logits.slice_axis(1, 1, rows)?, None)
                };
                self.selector.select_lattice_arrays(
                    &draft_hidden,
                    &draft_logits,
                    &anchor_ids,
                    spanned_layout,
                )?
            }
        };
        if allow_warmup_eval && compile && !self.compiled.prepared.load(Ordering::Relaxed) {
            MxArray::eval_arrays(&[&candidates, &scores])?;
            self.compiled.prepared.store(true, Ordering::Relaxed);
        }
        Ok((candidates, scores))
    }

    /// Run DFlash2 draft + selector over a [`DFlash2TargetView`] (such as
    /// `qwen4_exp`'s external embedding row store + resident quantized
    /// `lm_head`, or `inkling2`'s `embed_norm` + custom Metal `lm_head`) and
    /// return unevaluated `(candidates [1, L, K] Int32, scores [L, K, K] Float32)`.
    ///
    /// Always runs at full `max_len == self.config.block_size` (`7`, `rows = 8`)
    /// so the compiled embedded lattice / body graph never retraces.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn propose_tree_lattice_arrays_embedded(
        &self,
        target: &mut dyn DFlash2TargetView,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        self.propose_tree_lattice_arrays_embedded_inner(target, context, anchor, max_len, true)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_tree_lattice_arrays_embedded(
        &self,
        target: &mut dyn DFlash2TargetView,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        self.propose_tree_lattice_arrays_embedded_inner(target, context, anchor, max_len, true)
    }

    /// Graph-only counterpart to [`Self::propose_tree_lattice_arrays_embedded`]
    /// for single-CB merged `MetalDecodeAhead`: never runs hidden synchronous
    /// `MxArray::eval_arrays` warmup (nor synchronous draft-head cache builds)
    /// during graph construction, so deferred target commits and
    /// `pre_propose_handles` rollback stay strictly sound until the caller's
    /// single merged `async_eval` submission.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn propose_tree_lattice_arrays_embedded_graph_only(
        &self,
        target: &mut dyn DFlash2TargetView,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        self.propose_tree_lattice_arrays_embedded_inner(target, context, anchor, max_len, false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_tree_lattice_arrays_embedded_graph_only(
        &self,
        target: &mut dyn DFlash2TargetView,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<(MxArray, MxArray)> {
        self.propose_tree_lattice_arrays_embedded_inner(target, context, anchor, max_len, false)
    }

    fn propose_tree_lattice_arrays_embedded_inner(
        &self,
        target: &mut dyn DFlash2TargetView,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
        allow_warmup_eval: bool,
    ) -> Result<(MxArray, MxArray)> {
        if max_len == 0 {
            return Err(Error::from_reason(
                "DFlash2 propose_tree_lattice_arrays_embedded requires max_len > 0",
            ));
        }
        context.observe_token(anchor);
        let embedded_head = EmbeddedLmHead::from_target(target);
        let has_embedded_head = embedded_head.is_some();
        let has_tiled_kquant_head = embedded_head.is_some_and(|head| {
            head.as_quantized()
                .is_some_and(QuantizedLinear::is_kquant_tiled)
        });
        let project_proposals_only = target.project_proposals_only();
        let draft_head_source = embedded_head.or_else(|| {
            target
                .traced()
                .and_then(|(_, head)| head.map(EmbeddedLmHead::Proj))
        });
        let draft_head = self.resolve_draft_head_with_mode(
            draft_head_source,
            self.context_wide_vocab(context, anchor),
            allow_warmup_eval,
        )?;
        let gpu_compile = max_len == self.config.block_size
            && unsafe { sys::mlx_default_device() } == 1
            && self.execution_policy.compile_draft();
        // On Metal, compile the full embedded lattice (5L body + draft_head /
        // tiled K-quant target lm_head + topk16 + remap + hidden_projection +
        // selector_edges) into one `mlx::compile` graph whenever a resolved
        // draft head or tiled K-quant target head is active. Non-tiled Metal
        // fallbacks (e.g. Inkling-2-Mini with Q4=0 or Qwen4 wide non-tiled Q8)
        // stay on `compile_body` so their custom `target.logits(...)` path runs.
        let metal_embedded_eligible = !crate::accelerator::cuda_ops_available()
            && has_embedded_head
            && (draft_head.is_some() || has_tiled_kquant_head);
        let compile_embedded = (crate::accelerator::cuda_ops_available() && has_embedded_head)
            || metal_embedded_eligible;
        let compile_body = (!compile_embedded || self.selector.top_k > 64)
            && target.traced().is_none()
            && gpu_compile;
        let compile = (compile_embedded || compile_body) && gpu_compile;
        let embedded = self.embed_query_blocks(target, &[anchor], max_len)?;
        let compiled_pair =
            if compile_embedded && gpu_compile && self.compiled.prepared.load(Ordering::Relaxed) {
                if let Some(head) = EmbeddedLmHead::from_target(target) {
                    match self.propose_tree_lattice_compiled_embedded_with_mode(
                        &embedded,
                        anchor,
                        head,
                        draft_head.as_ref(),
                        context,
                        project_proposals_only,
                    ) {
                        Ok(pair) => pair,
                        Err(error) => {
                            self.compiled.disabled.store(true, Ordering::Relaxed);
                            return Err(error);
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };
        let (candidates, scores) = if let Some(pair) = compiled_pair {
            pair
        } else {
            let query_base = context.logical_len;
            let compiled_hidden = if compile_body && self.compiled.prepared.load(Ordering::Relaxed)
            {
                match self.forward_embedded_compiled(&embedded, context) {
                    Ok(hidden) => hidden,
                    Err(error) => {
                        self.compiled.disabled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            } else {
                None
            };
            let hidden = match compiled_hidden {
                Some(h) => h,
                None => self.forward_embedded(&embedded, query_base, context)?,
            };
            let rows = max_len as i64 + 1;
            let draft_hidden = hidden.slice_axis(1, 1, rows)?;
            let anchor_ids = MxArray::from_int32(&[anchor as i32], &[1])?;
            let fused_topk = {
                let head_source = EmbeddedLmHead::from_target(target).or_else(|| {
                    target
                        .traced()
                        .and_then(|(_, head)| head.map(EmbeddedLmHead::Proj))
                });
                self.try_fused_q4k_draft_topk(head_source, draft_head.as_ref(), &draft_hidden)?
            };
            if let Some((topk_ids, topk_vals)) = fused_topk {
                self.selector.select_lattice_arrays_from_topk(
                    &draft_hidden,
                    topk_ids,
                    topk_vals,
                    &anchor_ids,
                    None,
                    Some(DType::Float32),
                )?
            } else {
                let (draft_logits, spanned_layout) = if let Some(head) = draft_head.as_ref() {
                    (
                        head.forward_proposal_logits(&hidden, &draft_hidden, 1, rows)?,
                        head.spanned_layout(),
                    )
                } else if target.project_proposals_only()
                    || crate::accelerator::cuda_ops_available()
                {
                    // Project only the `block_size` proposal rows (skipping unused anchor
                    // row 0) when the target requests proposal-only logits (e.g. Metal
                    // Inkling-2-Mini) or on CUDA (matching `propose_tree_lattice_compiled_embedded`
                    // and hitting M=7 directly without computing or slicing row 0).
                    (target.logits(&draft_hidden)?, None)
                } else {
                    // Match `propose_tree_lattice_compiled_embedded`: run the full-vocab
                    // head on the whole block (anchor + proposals, M=8) so Metal keeps its
                    // K-quant M = 8 NAX route and eager/compiled stay bit-identical.
                    (target.logits(&hidden)?.slice_axis(1, 1, rows)?, None)
                };
                self.selector.select_lattice_arrays(
                    &draft_hidden,
                    &draft_logits,
                    &anchor_ids,
                    spanned_layout,
                )?
            }
        };
        if allow_warmup_eval && compile && !self.compiled.prepared.load(Ordering::Relaxed) {
            MxArray::eval_arrays(&[&candidates, &scores])?;
            self.compiled.prepared.store(true, Ordering::Relaxed);
        }
        Ok((candidates, scores))
    }

    /// Evaluate and read back device-resident `(candidates, scores)` into a
    /// host [`DraftLattice`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn lattice_from_arrays(
        &self,
        candidates: &MxArray,
        scores: &MxArray,
        max_len: usize,
    ) -> Result<super::verify_tree::DraftLattice> {
        self.lattice_from_arrays_inner(candidates, scores, max_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn lattice_from_arrays(
        &self,
        candidates: &MxArray,
        scores: &MxArray,
        max_len: usize,
    ) -> Result<super::verify_tree::DraftLattice> {
        self.lattice_from_arrays_inner(candidates, scores, max_len)
    }

    fn lattice_from_arrays_inner(
        &self,
        candidates: &MxArray,
        scores: &MxArray,
        max_len: usize,
    ) -> Result<super::verify_tree::DraftLattice> {
        if max_len == 0 {
            return Ok(super::verify_tree::DraftLattice::empty());
        }
        if !candidates.is_available() || !scores.is_available() {
            MxArray::eval_arrays(&[candidates, scores])?;
        }
        self.lattice_from_evaluated_arrays(candidates, scores, max_len)
    }

    fn lattice_from_evaluated_arrays(
        &self,
        candidates: &MxArray,
        scores: &MxArray,
        max_len: usize,
    ) -> Result<super::verify_tree::DraftLattice> {
        if max_len == 0 {
            return Ok(super::verify_tree::DraftLattice::empty());
        }
        let cand_i32 = candidates.to_int32()?;
        let scores_f32 = scores.to_float32()?;
        let top_k = self.selector.top_k;
        let expected_cands = max_len.saturating_mul(top_k);
        let expected_scores = expected_cands.saturating_mul(top_k);
        if cand_i32.len() != expected_cands || scores_f32.len() != expected_scores {
            return Err(Error::from_reason(format!(
                "DFlash2 tree lattice shape mismatch: got {} candidates / {} scores, expected {expected_cands} / {expected_scores}",
                cand_i32.len(),
                scores_f32.len()
            )));
        }
        let cand_u32 = cand_i32
            .iter()
            .map(|&id| {
                u32::try_from(id).map_err(|_| {
                    Error::from_reason(format!(
                        "DFlash2 tree lattice produced negative candidate id {id}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(super::verify_tree::DraftLattice::from_selector_scores(
            &cand_u32,
            &scores_f32,
            max_len,
            top_k,
        ))
    }

    /// Run DFlash2 draft + selector and materialize the full `[L, K, K]`
    /// conditional candidate lattice (`~7.6 KB` readback for `L=7, K=16`) for
    /// speculative verification tree construction.
    #[allow(dead_code)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn propose_tree_lattice(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<super::verify_tree::DraftLattice> {
        self.propose_tree_lattice_inner(target_embedding, target_lm_head, context, anchor, max_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_tree_lattice(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<super::verify_tree::DraftLattice> {
        self.propose_tree_lattice_inner(target_embedding, target_lm_head, context, anchor, max_len)
    }

    fn propose_tree_lattice_inner(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
    ) -> Result<super::verify_tree::DraftLattice> {
        if max_len == 0 {
            return Ok(super::verify_tree::DraftLattice::empty());
        }
        let (candidates, scores) = self.propose_tree_lattice_arrays(
            target_embedding,
            target_lm_head,
            context,
            anchor,
            max_len,
        )?;
        self.lattice_from_arrays(&candidates, &scores, max_len)
    }

    pub fn propose<R: Rng + ?Sized>(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
        temperature: f64,
        device_path: bool,
        confidence: Option<&mut Option<MxArray>>,
        rng: &mut R,
    ) -> Result<(SelectorPath, Vec<SparseDistribution>)> {
        self.propose_with(
            &mut DenseTargetView {
                embedding: target_embedding,
                lm_head: target_lm_head,
            },
            context,
            anchor,
            max_len,
            temperature,
            device_path,
            confidence,
            rng,
        )
    }

    /// [`Self::propose`] over any target's token table and head.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_with<R: Rng + ?Sized>(
        &self,
        target: &mut dyn DFlash2TargetView,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
        temperature: f64,
        device_path: bool,
        confidence: Option<&mut Option<MxArray>>,
        rng: &mut R,
    ) -> Result<(SelectorPath, Vec<SparseDistribution>)> {
        self.propose_with_inner(
            target,
            context,
            anchor,
            max_len,
            temperature,
            device_path,
            confidence,
            rng,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn propose_with<R: Rng + ?Sized>(
        &self,
        target: &mut dyn DFlash2TargetView,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
        temperature: f64,
        device_path: bool,
        confidence: Option<&mut Option<MxArray>>,
        rng: &mut R,
    ) -> Result<(SelectorPath, Vec<SparseDistribution>)> {
        self.propose_with_inner(
            target,
            context,
            anchor,
            max_len,
            temperature,
            device_path,
            confidence,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn propose_with_inner<R: Rng + ?Sized>(
        &self,
        target: &mut dyn DFlash2TargetView,
        context: &mut DFlash2ContextCache,
        anchor: u32,
        max_len: usize,
        temperature: f64,
        device_path: bool,
        confidence: Option<&mut Option<MxArray>>,
        rng: &mut R,
    ) -> Result<(SelectorPath, Vec<SparseDistribution>)> {
        // Observe the current anchor (prefill first token or previous boundary
        // token) before deciding narrow vs full draft head.
        context.observe_token(anchor);
        context.save_pre_propose_handles();
        let phase_time = std::env::var("MLX_DFLASH2_PHASE_TIME").is_ok();
        let t0 = std::time::Instant::now();
        let head_len = target
            .proposal_head_limit()
            .map_or(max_len, |limit| limit.clamp(1, max_len));
        let has_traced = target.traced().is_some();
        let has_embedded_head = !has_traced && EmbeddedLmHead::from_target(target).is_some();
        let draft_head_source = target
            .traced()
            .and_then(|(_, head)| head.map(EmbeddedLmHead::Proj))
            .or_else(|| EmbeddedLmHead::from_target(target));
        let draft_head =
            self.resolve_draft_head(draft_head_source, self.context_wide_vocab(context, anchor))?;
        let gpu_compile = max_len == self.config.block_size
            && unsafe { sys::mlx_default_device() } == 1
            && self.execution_policy.compile_draft();
        let compile_embedded = has_embedded_head && crate::accelerator::cuda_ops_available();
        let compile_full = device_path
            && (has_traced || compile_embedded)
            && is_greedy_temperature(temperature)
            && gpu_compile;
        let compile_sampled_lattice = !compile_full
            && gpu_compile
            && crate::accelerator::cuda_ops_available()
            && !is_greedy_temperature(temperature)
            && (has_traced || compile_embedded)
            && head_len == max_len
            && confidence.is_none();
        let compile_body = !compile_full && !compile_sampled_lattice && gpu_compile;
        let compile = compile_full || compile_sampled_lattice || compile_body;
        // Only full proposals compile: a budget-limited tail would otherwise
        // pay for a new graph used once. The first full proposal runs eager
        // and is explicitly evaluated below before prepared becomes true, so
        // even a failed verification leaves materialized captured weights.
        let mut pre_embedded: Option<MxArray> = None;
        if compile_full && self.compiled.prepared.load(Ordering::Relaxed) {
            if let Some((target_embedding, target_lm_head)) = target.traced() {
                let ids = parallel_query_ids(anchor, self.config.mask_token_id, max_len);
                let block = MxArray::from_int32(&ids, &[1, ids.len() as i64])?;
                match self.propose_compiled(
                    target_embedding,
                    target_lm_head,
                    draft_head.as_ref(),
                    context,
                    &block,
                    confidence.is_some(),
                ) {
                    Ok(Some((path, probabilities))) => {
                        if let Some(out) = confidence {
                            *out = probabilities;
                        }
                        return Ok((SelectorPath::Device(path), Vec::new()));
                    }
                    Ok(None) => {}
                    Err(error) => {
                        self.compiled.disabled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            } else if compile_embedded {
                let embedded = self.embed_query_blocks(target, &[anchor], max_len)?;
                let compiled_res = if let Some(head) = EmbeddedLmHead::from_target(target) {
                    self.propose_compiled_embedded(
                        &embedded,
                        anchor,
                        head,
                        draft_head.as_ref(),
                        context,
                        head_len as i64,
                        confidence.is_some(),
                    )
                } else {
                    Ok(None)
                };
                match compiled_res {
                    Ok(Some((path, probabilities))) => {
                        if let Some(out) = confidence {
                            *out = probabilities;
                        }
                        return Ok((SelectorPath::Device(path), Vec::new()));
                    }
                    Ok(None) => {
                        pre_embedded = Some(embedded);
                    }
                    Err(error) => {
                        self.compiled.disabled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            }
        } else if compile_sampled_lattice && self.compiled.prepared.load(Ordering::Relaxed) {
            if let Some((target_embedding, target_lm_head)) = target.traced() {
                let ids = parallel_query_ids(anchor, self.config.mask_token_id, max_len);
                let block = MxArray::from_int32(&ids, &[1, ids.len() as i64])?;
                match self.propose_tree_lattice_compiled(
                    target_embedding,
                    target_lm_head,
                    draft_head.as_ref(),
                    context,
                    &block,
                ) {
                    Ok(Some((candidates, scores))) => {
                        return self.selector.select_from_lattice(
                            &candidates,
                            &scores,
                            head_len,
                            temperature,
                            device_path,
                            None,
                            rng,
                        );
                    }
                    Ok(None) => {}
                    Err(error) => {
                        self.compiled.disabled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            } else if compile_embedded {
                let embedded = self.embed_query_blocks(target, &[anchor], max_len)?;
                let compiled_res = if let Some(head) = EmbeddedLmHead::from_target(target) {
                    self.propose_tree_lattice_compiled_embedded(
                        &embedded,
                        anchor,
                        head,
                        draft_head.as_ref(),
                        context,
                    )
                } else {
                    Ok(None)
                };
                match compiled_res {
                    Ok(Some((candidates, scores))) => {
                        return self.selector.select_from_lattice(
                            &candidates,
                            &scores,
                            head_len,
                            temperature,
                            device_path,
                            None,
                            rng,
                        );
                    }
                    Ok(None) => {
                        pre_embedded = Some(embedded);
                    }
                    Err(error) => {
                        self.compiled.disabled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            }
        }
        let query_base = context.logical_len;
        let embedded = match pre_embedded {
            Some(e) => e,
            None => self.embed_query_blocks(target, &[anchor], max_len)?,
        };
        let compiled_hidden = if (compile_body || compile_sampled_lattice)
            && self.compiled.prepared.load(Ordering::Relaxed)
        {
            match self.forward_embedded_compiled(&embedded, context) {
                Ok(h) => h,
                Err(error) => {
                    self.compiled.disabled.store(true, Ordering::Relaxed);
                    return Err(error);
                }
            }
        } else {
            None
        };
        let hidden = match compiled_hidden {
            Some(h) => h,
            None => self.forward_embedded(&embedded, query_base, context)?,
        };
        let rows = head_len as i64 + 1;
        let draft_hidden = hidden.slice_axis(1, 1, rows)?;
        let fused_topk = {
            let head_source = target
                .traced()
                .and_then(|(_, head)| head.map(EmbeddedLmHead::Proj))
                .or_else(|| EmbeddedLmHead::from_target(target));
            self.try_fused_q4k_draft_topk(head_source, draft_head.as_ref(), &draft_hidden)?
        };
        let (out, phase_probe) = if let Some((topk_ids, topk_vals)) = fused_topk {
            let anchor_ids = MxArray::from_int32(&[anchor as i32], &[1])?;
            let (candidates, scores) = self.selector.select_lattice_arrays_from_topk(
                &draft_hidden,
                topk_ids,
                topk_vals,
                &anchor_ids,
                None,
                Some(DType::Float32),
            )?;
            let out = self.selector.select_from_lattice(
                &candidates,
                &scores,
                head_len,
                temperature,
                device_path,
                confidence,
                rng,
            )?;
            (out, scores)
        } else {
            let (hidden, logits, spanned_layout) = if let Some(head) = draft_head.as_ref() {
                let draft_logits = head.forward_proposal_logits(&hidden, &draft_hidden, 1, rows)?;
                (draft_hidden, draft_logits, head.spanned_layout())
            } else if target.project_proposals_only() || crate::accelerator::cuda_ops_available() {
                // Project only the proposal rows (skipping unused anchor row 0) when
                // the target requests proposal-only logits or on CUDA (keeping eager
                // and compiled bit-identical without projecting row 0).
                let draft_logits = target.logits(&draft_hidden)?;
                (draft_hidden, draft_logits, None)
            } else {
                // The head runs on the whole block (anchor + proposals, 8 rows), the
                // height its K-quant M = 8 route serves, and the anchor row's logits
                // are dropped: at 7 rows the head took the per-row kernel and cost
                // more than at 8.
                let logits = target.logits(&hidden)?;
                let draft_logits = logits.slice_axis(1, 1, rows)?;
                (draft_hidden, draft_logits, None)
            };
            let out = self.selector.select_spanned(
                &hidden,
                &logits,
                anchor,
                temperature,
                device_path,
                spanned_layout,
                confidence,
                rng,
            )?;
            (out, logits)
        };
        if compile && !self.compiled.prepared.load(Ordering::Relaxed) {
            // This one-time boundary also makes direct Rust callers safe when
            // they propose again before consuming the previous path.
            match &out.0 {
                SelectorPath::Device(path) => {
                    MxArray::eval_arrays(&[path])?;
                    self.compiled.prepared.store(true, Ordering::Relaxed);
                }
                SelectorPath::Sampled { ids, .. } => {
                    MxArray::eval_arrays(&[ids])?;
                    self.compiled.prepared.store(true, Ordering::Relaxed);
                }
                SelectorPath::Host(_) if compile_body || compile_sampled_lattice => {
                    self.compiled.prepared.store(true, Ordering::Relaxed);
                }
                SelectorPath::Host(_) => {}
            }
        }
        if phase_time {
            eprintln!("[dflash2-phase] draft-build: {:?}", t0.elapsed());
            let t = std::time::Instant::now();
            if let SelectorPath::Device(ids) = &out.0 {
                MxArray::eval_arrays(&[ids])?;
            } else {
                MxArray::eval_arrays(&[&phase_probe])?;
            }
            eprintln!("[dflash2-phase] draft+selector: {:?}", t.elapsed());
        }
        Ok(out)
    }

    /// Validate that `cache` can accept `keep` new context rows for this model
    /// before entering a multi-lane batched append (so one malformed lane cannot
    /// reject healthy peers during `DFlash2ContextCache::append_batched`'s pre-check).
    pub(crate) fn validate_context_for_append(
        &self,
        cache: &DFlash2ContextCache,
        keep: usize,
    ) -> Result<()> {
        if keep == 0 {
            return Err(Error::from_reason(
                "DFlash2ContextCache::append_batched requires non-empty token_ids per lane",
            ));
        }
        if usize::try_from(cache.logical_len).ok() != Some(cache.token_history.len()) {
            return Err(Error::from_reason(format!(
                "DFlash2 context provenance length {} does not match logical length {}",
                cache.token_history.len(),
                cache.logical_len
            )));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(Error::from_reason(format!(
                "DFlash2 context layer count {} != model layers {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let keep_i32 = i32::try_from(keep).map_err(|_| {
            Error::from_reason(format!(
                "DFlash2 context append row count {keep} exceeds i32"
            ))
        })?;
        cache
            .logical_len
            .checked_add(keep_i32)
            .ok_or_else(|| Error::from_reason("DFlash2 context length overflow"))?;
        Ok(())
    }

    /// Snapshot each layer's ring `end` cursor so a batched-append error handler
    /// can distinguish untouched lanes from a partially mutated failing lane.
    pub(crate) fn context_window_ends(cache: &DFlash2ContextCache) -> Vec<i64> {
        cache.layers.iter().map(|window| window.end).collect()
    }

    /// Test-only fault injector: replaces `cache.layers[layer].keys` with a 1×1×1×1
    /// buffer so the next `append` to that layer fails deterministically inside
    /// `DraftKvWindow::store_rows` after earlier layers have already mutated.
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::unwrap_used)]
    pub fn corrupt_window_buffer_for_test(cache: &mut DFlash2ContextCache, layer: usize) {
        let idx = layer.min(cache.layers.len().saturating_sub(1));
        if let Some(window) = cache.layers.get_mut(idx) {
            window.keys = Some(MxArray::zeros(&[1, 1, 1, 1], Some(DType::BFloat16)).unwrap());
        }
    }

    /// Batched multi-lane proposal over a [`DFlash2TargetView`]: runs ONE
    /// `[N, block_len + 1]` embed, ONE batched 5-layer draft pass (with exact
    /// per-lane KV windows & RoPE offsets), ONE `[N, head_len, valid_vocab]`
    /// `lm_head` matmul, and per-lane candidate selection returning one `Result`
    /// per lane so a fault on one lane never aborts healthy peers.
    ///
    /// Keeps `N == 1` on [`Self::propose_with`] (preserving the compiled solo
    /// graph). When any lane requires `wide_vocab`, keeps the wave batched using
    /// the full valid draft head rather than bailing out to per-lane calls,
    /// falling back per-lane only if the shared batched forward stage errors.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn propose_with_batched(
        &self,
        target: &mut dyn DFlash2TargetView,
        lanes: &mut [DFlash2BatchProposalLane<'_>],
        rngs: &mut [&mut dyn Rng],
        block_len: usize,
    ) -> Vec<Result<(SelectorPath, Vec<SparseDistribution>, Option<MxArray>)>> {
        self.propose_with_batched_inner(target, lanes, rngs, block_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_with_batched(
        &self,
        target: &mut dyn DFlash2TargetView,
        lanes: &mut [DFlash2BatchProposalLane<'_>],
        rngs: &mut [&mut dyn Rng],
        block_len: usize,
    ) -> Vec<Result<(SelectorPath, Vec<SparseDistribution>, Option<MxArray>)>> {
        self.propose_with_batched_inner(target, lanes, rngs, block_len)
    }

    fn propose_with_batched_inner(
        &self,
        target: &mut dyn DFlash2TargetView,
        lanes: &mut [DFlash2BatchProposalLane<'_>],
        rngs: &mut [&mut dyn Rng],
        block_len: usize,
    ) -> Vec<Result<(SelectorPath, Vec<SparseDistribution>, Option<MxArray>)>> {
        if lanes.len() != rngs.len() {
            let reason = format!(
                "DFlash2 propose_with_batched lanes ({}) != rngs ({})",
                lanes.len(),
                rngs.len()
            );
            return (0..lanes.len())
                .map(|_| Err(Error::from_reason(reason.clone())))
                .collect();
        }
        if block_len == 0 {
            return (0..lanes.len())
                .map(|_| {
                    Err(Error::from_reason(
                        "DFlash2 propose_with_batched requires block_len > 0",
                    ))
                })
                .collect();
        }
        if lanes.is_empty() {
            return Vec::new();
        }
        let run_per_lane = |target: &mut dyn DFlash2TargetView,
                            lanes: &mut [DFlash2BatchProposalLane<'_>],
                            rngs: &mut [&mut dyn Rng]| {
            lanes
                .iter_mut()
                .zip(rngs.iter_mut())
                .map(|(lane, rng)| {
                    let mut conf = None;
                    let (path, sparse) = self.propose_with(
                        target,
                        lane.context,
                        lane.anchor,
                        block_len,
                        lane.temperature,
                        lane.device_path,
                        lane.want_confidence.then_some(&mut conf),
                        *rng,
                    )?;
                    Ok((path, sparse, conf))
                })
                .collect::<Vec<_>>()
        };
        if lanes.len() == 1 {
            return run_per_lane(target, lanes, rngs);
        }

        for lane in lanes.iter_mut() {
            lane.context.observe_token(lane.anchor);
        }

        // Snapshot committed ring handles before `forward_embedded_batched` mutates
        // `DraftKvWindow` via `with_block` so a failed build or deferred eval can
        // restore clean committed buffers before retrying solo.
        for lane in lanes.iter_mut() {
            lane.context.save_pre_propose_handles();
        }

        enum BatchedDraftHeadOut {
            FusedTopK {
                candidates: MxArray,
                unary: MxArray,
            },
            Logits {
                logits: MxArray,
                spanned_layout: Option<spanned_head::SpannedVocabLayout>,
            },
        }

        let shared = (|| -> Result<(MxArray, BatchedDraftHeadOut)> {
            let head_len = target
                .proposal_head_limit()
                .map_or(block_len, |limit| limit.clamp(1, block_len));
            let draft_head_source = target
                .traced()
                .and_then(|(_, head)| head.map(EmbeddedLmHead::Proj))
                .or_else(|| EmbeddedLmHead::from_target(target));
            // Keep mixed narrow/wide batches fused on the full valid head
            // (strict superset of narrow spanned vocab) while preserving
            // each lane's own `observe_token` / `context_wide_vocab` state.
            let any_wide_vocab = (crate::accelerator::cuda_ops_available()
                || self.has_spanned_metal_head())
                && lanes
                    .iter()
                    .any(|l| self.context_wide_vocab(l.context, l.anchor));
            let draft_head = self.resolve_draft_head(draft_head_source, any_wide_vocab)?;

            let anchors: Vec<u32> = lanes.iter().map(|lane| lane.anchor).collect();
            let embedded = self.embed_query_blocks(target, &anchors, block_len)?;

            let mut contexts = lanes
                .iter_mut()
                .map(|lane| &mut *lane.context)
                .collect::<Vec<_>>();
            let compile_batched = block_len == self.config.block_size
                && unsafe { sys::mlx_default_device() } == 1
                && self.execution_policy.compile_draft()
                && (self.compiled.prepared.load(Ordering::Relaxed)
                    || self.body_weights_materialized());
            let compiled_hidden = if compile_batched {
                match self.forward_embedded_compiled_batched(&embedded, &mut contexts) {
                    Ok(h) => h,
                    Err(error) => {
                        self.compiled.disabled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            } else {
                None
            };
            let hidden = match compiled_hidden {
                Some(h) => h,
                None => self.forward_embedded_batched(&embedded, &mut contexts)?,
            };

            let rows = head_len as i64 + 1;
            let draft_hidden = hidden.slice_axis(1, 1, rows)?;
            let fused_topk = {
                let head_source = target
                    .traced()
                    .and_then(|(_, head)| head.map(EmbeddedLmHead::Proj))
                    .or_else(|| EmbeddedLmHead::from_target(target));
                self.try_fused_q4k_draft_topk(head_source, draft_head.as_ref(), &draft_hidden)?
            };
            if let Some((candidates, unary)) = fused_topk {
                return Ok((
                    draft_hidden,
                    BatchedDraftHeadOut::FusedTopK { candidates, unary },
                ));
            }
            let (draft_logits, spanned_layout) = if let Some(head) = draft_head.as_ref() {
                (
                    head.forward_proposal_logits(&hidden, &draft_hidden, 1, rows)?,
                    head.spanned_layout(),
                )
            } else if target.project_proposals_only() || crate::accelerator::cuda_ops_available() {
                (target.logits(&draft_hidden)?, None)
            } else {
                let logits = target.logits(&hidden)?;
                (logits.slice_axis(1, 1, rows)?, None)
            };
            Ok((
                draft_hidden,
                BatchedDraftHeadOut::Logits {
                    logits: draft_logits,
                    spanned_layout,
                },
            ))
        })();

        let (draft_hidden, head_out) = match shared {
            Ok(tuple) => tuple,
            Err(_) => {
                for lane in lanes.iter_mut() {
                    lane.context.restore_pre_propose_handles();
                }
                return run_per_lane(target, lanes, rngs);
            }
        };

        let out = match head_out {
            BatchedDraftHeadOut::FusedTopK { candidates, unary } => {
                self.selector.select_batched_from_topk(
                    &draft_hidden,
                    candidates,
                    unary,
                    lanes,
                    None,
                    Some(DType::Float32),
                    rngs,
                )
            }
            BatchedDraftHeadOut::Logits {
                logits,
                spanned_layout,
            } => self.selector.select_batched_spanned(
                &draft_hidden,
                &logits,
                lanes,
                spanned_layout,
                rngs,
            ),
        };
        let out = match out {
            Ok(out) => out,
            Err(_) => {
                drop(draft_hidden);
                for lane in lanes.iter_mut() {
                    lane.context.restore_pre_propose_handles();
                }
                return run_per_lane(target, lanes, rngs);
            }
        };
        if lanes.len() > 1 && out.iter().all(Result::is_err) {
            drop(out);
            drop(draft_hidden);
            for lane in lanes.iter_mut() {
                lane.context.restore_pre_propose_handles();
            }
            return run_per_lane(target, lanes, rngs);
        }
        out
    }

    /// Batched multi-lane tree lattice arrays over a [`DFlash2TargetView`]:
    /// runs ONE `[N, block_len + 1]` embed, ONE batched 5-layer draft pass
    /// (compiled when eligible, with exact per-lane KV windows & RoPE offsets),
    /// ONE `[N, block_len, valid_vocab]` `lm_head` matmul, and ONE batched
    /// `topk16` + `hidden_projection` + edge scoring pass, returning lazy
    /// per-lane `(candidates [1, L, K] Int32, scores [L, K, K] Float32)` pairs
    /// matching [`Self::propose_tree_lattice_arrays_embedded`].
    ///
    /// Keeps `N == 1` on [`Self::propose_tree_lattice_arrays_embedded`]
    /// (preserving the compiled solo lattice graph), and falls back per-lane
    /// cleanly if the shared batched forward or selector stage errors.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn propose_tree_lattice_arrays_batched(
        &self,
        target: &mut dyn DFlash2TargetView,
        contexts: &mut [&mut DFlash2ContextCache],
        anchors: &[u32],
        block_len: usize,
    ) -> Vec<Result<(MxArray, MxArray)>> {
        self.propose_tree_lattice_arrays_batched_inner(target, contexts, anchors, block_len, true)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_tree_lattice_arrays_batched(
        &self,
        target: &mut dyn DFlash2TargetView,
        contexts: &mut [&mut DFlash2ContextCache],
        anchors: &[u32],
        block_len: usize,
    ) -> Vec<Result<(MxArray, MxArray)>> {
        self.propose_tree_lattice_arrays_batched_inner(target, contexts, anchors, block_len, true)
    }

    /// Graph-only counterpart to [`Self::propose_tree_lattice_arrays_batched`]
    /// for single-CB merged multi-lane `MetalDecodeAhead`: never triggers
    /// hidden synchronous `MxArray::eval_arrays` warmup (including on `N == 1`
    /// or per-lane fallback) or synchronous draft-head cache builds during
    /// graph construction.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn propose_tree_lattice_arrays_batched_graph_only(
        &self,
        target: &mut dyn DFlash2TargetView,
        contexts: &mut [&mut DFlash2ContextCache],
        anchors: &[u32],
        block_len: usize,
    ) -> Vec<Result<(MxArray, MxArray)>> {
        self.propose_tree_lattice_arrays_batched_inner(target, contexts, anchors, block_len, false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_tree_lattice_arrays_batched_graph_only(
        &self,
        target: &mut dyn DFlash2TargetView,
        contexts: &mut [&mut DFlash2ContextCache],
        anchors: &[u32],
        block_len: usize,
    ) -> Vec<Result<(MxArray, MxArray)>> {
        self.propose_tree_lattice_arrays_batched_inner(target, contexts, anchors, block_len, false)
    }

    fn propose_tree_lattice_arrays_batched_inner(
        &self,
        target: &mut dyn DFlash2TargetView,
        contexts: &mut [&mut DFlash2ContextCache],
        anchors: &[u32],
        block_len: usize,
        allow_warmup_eval: bool,
    ) -> Vec<Result<(MxArray, MxArray)>> {
        if contexts.len() != anchors.len() {
            let reason = format!(
                "DFlash2 propose_tree_lattice_arrays_batched contexts ({}) != anchors ({})",
                contexts.len(),
                anchors.len()
            );
            return (0..contexts.len())
                .map(|_| Err(Error::from_reason(reason.clone())))
                .collect();
        }
        if block_len == 0 {
            return (0..contexts.len())
                .map(|_| {
                    Err(Error::from_reason(
                        "DFlash2 propose_tree_lattice_arrays_batched requires block_len > 0",
                    ))
                })
                .collect();
        }
        if contexts.is_empty() {
            return Vec::new();
        }
        let run_per_lane = |target: &mut dyn DFlash2TargetView,
                            contexts: &mut [&mut DFlash2ContextCache],
                            anchors: &[u32]| {
            contexts
                .iter_mut()
                .zip(anchors.iter().copied())
                .map(|(ctx, anchor)| {
                    self.propose_tree_lattice_arrays_embedded_inner(
                        target,
                        ctx,
                        anchor,
                        block_len,
                        allow_warmup_eval,
                    )
                })
                .collect::<Vec<_>>()
        };
        if contexts.len() == 1 {
            return run_per_lane(target, contexts, anchors);
        }

        for (ctx, &anchor) in contexts.iter_mut().zip(anchors.iter()) {
            ctx.observe_token(anchor);
            ctx.save_pre_propose_handles();
        }

        let shared = (|| -> Result<Vec<(MxArray, MxArray)>> {
            let (
                has_traced,
                has_embedded_head,
                has_tiled_kquant_head,
                project_proposals_only,
                draft_head,
            ) = {
                let has_traced = target.traced().is_some();
                let embedded_head = EmbeddedLmHead::from_target(target);
                let has_embedded_head = embedded_head.is_some();
                let has_tiled_kquant_head = embedded_head.is_some_and(|head| {
                    head.as_quantized()
                        .is_some_and(QuantizedLinear::is_kquant_tiled)
                });
                let project_proposals_only = target.project_proposals_only();
                let draft_head_source = embedded_head.or_else(|| {
                    target
                        .traced()
                        .and_then(|(_, head)| head.map(EmbeddedLmHead::Proj))
                });
                let any_wide_vocab = (crate::accelerator::cuda_ops_available()
                    || self.has_spanned_metal_head())
                    && contexts
                        .iter()
                        .zip(anchors.iter())
                        .any(|(ctx, &anchor)| self.context_wide_vocab(ctx, anchor));
                let draft_head = self.resolve_draft_head_with_mode(
                    draft_head_source,
                    any_wide_vocab,
                    allow_warmup_eval,
                )?;
                (
                    has_traced,
                    has_embedded_head,
                    has_tiled_kquant_head,
                    project_proposals_only,
                    draft_head,
                )
            };

            let embedded = self.embed_query_blocks(target, anchors, block_len)?;
            let compile_batched = block_len == self.config.block_size
                && unsafe { sys::mlx_default_device() } == 1
                && self.execution_policy.compile_draft()
                && (self.compiled.prepared.load(Ordering::Relaxed)
                    || self.body_weights_materialized());
            let compiled_hidden = if compile_batched {
                match self.forward_embedded_compiled_batched(&embedded, contexts) {
                    Ok(h) => h,
                    Err(error) => {
                        self.compiled.disabled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            } else {
                None
            };
            let hidden = match compiled_hidden {
                Some(h) => h,
                None => self.forward_embedded_batched(&embedded, contexts)?,
            };

            let metal_batched_head_eligible = !crate::accelerator::cuda_ops_available()
                && ((!has_traced && draft_head.is_some())
                    || (has_embedded_head && has_tiled_kquant_head));
            let cuda_batched_head_eligible =
                crate::accelerator::cuda_ops_available() && !has_traced && has_embedded_head;
            if compile_batched && (metal_batched_head_eligible || cuda_batched_head_eligible) {
                let head_res = {
                    let embedded_head = EmbeddedLmHead::from_target(target);
                    self.select_tree_lattice_head_compiled_batched(
                        &hidden,
                        anchors,
                        embedded_head,
                        draft_head.as_ref(),
                        project_proposals_only,
                    )
                };
                match head_res {
                    Ok(Some(pairs)) => return Ok(pairs),
                    Ok(None) => {}
                    Err(error) => {
                        self.compiled.disabled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                }
            }

            let rows = block_len as i64 + 1;
            let draft_hidden = hidden.slice_axis(1, 1, rows)?;
            let fused_topk = {
                let head_source = EmbeddedLmHead::from_target(target).or_else(|| {
                    target
                        .traced()
                        .and_then(|(_, head)| head.map(EmbeddedLmHead::Proj))
                });
                self.try_fused_q4k_draft_topk(head_source, draft_head.as_ref(), &draft_hidden)?
            };
            if let Some((topk_ids, topk_vals)) = fused_topk {
                return self.selector.select_lattice_arrays_batched_from_topk(
                    &draft_hidden,
                    topk_ids,
                    topk_vals,
                    anchors,
                    None,
                    Some(DType::Float32),
                );
            }
            let (draft_logits, spanned_layout) = if let Some(head) = draft_head.as_ref() {
                (
                    head.forward_proposal_logits(&hidden, &draft_hidden, 1, rows)?,
                    head.spanned_layout(),
                )
            } else if target.project_proposals_only() || crate::accelerator::cuda_ops_available() {
                (target.logits(&draft_hidden)?, None)
            } else {
                let logits = target.logits(&hidden)?;
                (logits.slice_axis(1, 1, rows)?, None)
            };
            self.selector.select_lattice_arrays_batched(
                &draft_hidden,
                &draft_logits,
                anchors,
                spanned_layout,
            )
        })();

        match shared {
            Ok(pairs) => pairs.into_iter().map(Ok).collect(),
            Err(_) => {
                for ctx in contexts.iter_mut() {
                    ctx.restore_pre_propose_handles();
                    ctx.save_pre_propose_handles();
                }
                run_per_lane(target, contexts, anchors)
            }
        }
    }

    /// Batched multi-lane tree lattice proposal returning materialized host
    /// [`super::verify_tree::DraftLattice`]s across all `N` lanes in ONE
    /// single `MxArray::eval_arrays` sync (ready for
    /// `build_verify_tree_cost_aware` / `build_sampled_verify_tree_with_budget`).
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn propose_tree_lattice_batched(
        &self,
        target: &mut dyn DFlash2TargetView,
        contexts: &mut [&mut DFlash2ContextCache],
        anchors: &[u32],
        block_len: usize,
    ) -> Vec<Result<super::verify_tree::DraftLattice>> {
        self.propose_tree_lattice_batched_inner(target, contexts, anchors, block_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn propose_tree_lattice_batched(
        &self,
        target: &mut dyn DFlash2TargetView,
        contexts: &mut [&mut DFlash2ContextCache],
        anchors: &[u32],
        block_len: usize,
    ) -> Vec<Result<super::verify_tree::DraftLattice>> {
        self.propose_tree_lattice_batched_inner(target, contexts, anchors, block_len)
    }

    fn propose_tree_lattice_batched_inner(
        &self,
        target: &mut dyn DFlash2TargetView,
        contexts: &mut [&mut DFlash2ContextCache],
        anchors: &[u32],
        block_len: usize,
    ) -> Vec<Result<super::verify_tree::DraftLattice>> {
        if contexts.len() != anchors.len() {
            let reason = format!(
                "DFlash2 propose_tree_lattice_batched contexts ({}) != anchors ({})",
                contexts.len(),
                anchors.len()
            );
            return (0..contexts.len())
                .map(|_| Err(Error::from_reason(reason.clone())))
                .collect();
        }
        if contexts.is_empty() {
            return Vec::new();
        }
        if block_len == 0 {
            return (0..contexts.len())
                .map(|_| Ok(super::verify_tree::DraftLattice::empty()))
                .collect();
        }
        let pairs = self
            .propose_tree_lattice_arrays_batched_inner(target, contexts, anchors, block_len, true);
        let eval_refs: Vec<&MxArray> = pairs
            .iter()
            .filter_map(|r| r.as_ref().ok())
            .flat_map(|(cands, scores)| [cands, scores])
            .collect();
        if !eval_refs.is_empty()
            && let Err(err) = MxArray::eval_arrays(&eval_refs)
        {
            drop(eval_refs);
            drop(pairs);
            if contexts.len() > 1 {
                for ctx in contexts.iter_mut() {
                    ctx.restore_pre_propose_handles();
                }
                return contexts
                    .iter_mut()
                    .zip(anchors.iter().copied())
                    .map(|(ctx, anchor)| {
                        let (cands, scores) = self
                            .propose_tree_lattice_arrays_embedded(target, ctx, anchor, block_len)?;
                        self.lattice_from_arrays(&cands, &scores, block_len)
                    })
                    .collect();
            }
            return vec![Err(err)];
        }
        pairs
            .into_iter()
            .map(|res| {
                let (cands, scores) = res?;
                self.lattice_from_evaluated_arrays(&cands, &scores, block_len)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen3_5::config::Qwen3_5Config;

    struct UntracedTestTargetView<'a> {
        embedding: &'a Embedding,
        fail_batched_logits: bool,
    }

    impl DFlash2TargetView for UntracedTestTargetView<'_> {
        fn embed(&mut self, block: &MxArray, _ids: &[i32]) -> Result<MxArray> {
            self.embedding.forward(block)
        }

        fn logits(&mut self, hidden: &MxArray) -> Result<MxArray> {
            if self.fail_batched_logits && hidden.shape_at(0)? > 1 {
                return Err(Error::from_reason("injected batched logits failure"));
            }
            self.embedding.as_linear(hidden)
        }

        fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)> {
            None
        }
    }

    fn test_target_config() -> Qwen3_5Config {
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 256,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        }
    }

    fn seed_context(model: &DFlash2Model, hidden: i64) -> DFlash2ContextCache {
        let mut ctx = DFlash2ContextCache::new(&model.config);
        let taps: Vec<MxArray> = (0..model.config.target_layers.len())
            .map(|_| MxArray::ones(&[1, 2, hidden], Some(DType::BFloat16)).unwrap())
            .collect();
        let fused = model.fuse_context(&taps).unwrap();
        model
            .append_context_batched_store(&mut ctx, &fused, 0, &[1, 2])
            .unwrap();
        ctx.eval().unwrap();
        ctx
    }

    #[test]
    fn graph_only_propose_skips_warmup_eval_when_unprepared() {
        let target_cfg = test_target_config();
        let block_len = 2;
        let mut model = tiny_dflash2_model_with_block(&target_cfg, block_len).unwrap();
        model.execution_policy = DraftExecutionPolicy::from_values(Some("1"), Some("1"));
        assert!(!model.compiled.prepared.load(Ordering::Relaxed));

        let mut embedding =
            Embedding::new(target_cfg.vocab_size as u32, target_cfg.hidden_size as u32).unwrap();
        let emb_w = MxArray::random_normal(
            &[target_cfg.vocab_size as i64, target_cfg.hidden_size as i64],
            0.0,
            0.02,
            Some(DType::BFloat16),
        )
        .unwrap();
        emb_w.eval();
        embedding.load_weight(&emb_w).unwrap();

        let hidden = target_cfg.hidden_size as i64;
        let mut ctx_solo = seed_context(&model, hidden);
        let mut view = UntracedTestTargetView {
            embedding: &embedding,
            fail_batched_logits: false,
        };

        // 1. Solo graph-only must leave outputs unevaluated and `prepared == false`.
        let (cands, scores) = model
            .propose_tree_lattice_arrays_embedded_graph_only(&mut view, &mut ctx_solo, 3, block_len)
            .unwrap();
        assert!(!model.compiled.prepared.load(Ordering::Relaxed));
        assert!(!unsafe { sys::mlx_array_is_available(cands.as_raw_ptr()) });
        assert!(!unsafe { sys::mlx_array_is_available(scores.as_raw_ptr()) });
        MxArray::eval_arrays(&[&cands, &scores]).unwrap();

        // 2. Batched graph-only N == 1 (direct `run_per_lane`) must skip warmup eval.
        let mut ctx_one = seed_context(&model, hidden);
        let mut one_refs = [&mut ctx_one];
        let one_out = model.propose_tree_lattice_arrays_batched_graph_only(
            &mut view,
            &mut one_refs,
            &[4],
            block_len,
        );
        assert_eq!(one_out.len(), 1);
        let (c1, s1) = one_out.into_iter().next().unwrap().unwrap();
        assert!(!model.compiled.prepared.load(Ordering::Relaxed));
        assert!(!unsafe { sys::mlx_array_is_available(c1.as_raw_ptr()) });
        assert!(!unsafe { sys::mlx_array_is_available(s1.as_raw_ptr()) });

        // 3. Batched graph-only N == 2 (shared path) must skip warmup eval.
        let mut ctx_a = seed_context(&model, hidden);
        let mut ctx_b = seed_context(&model, hidden);
        let mut two_refs = [&mut ctx_a, &mut ctx_b];
        let two_out = model.propose_tree_lattice_arrays_batched_graph_only(
            &mut view,
            &mut two_refs,
            &[5, 6],
            block_len,
        );
        assert_eq!(two_out.len(), 2);
        assert!(!model.compiled.prepared.load(Ordering::Relaxed));
        for pair in two_out {
            let (c, s) = pair.unwrap();
            assert!(!unsafe { sys::mlx_array_is_available(c.as_raw_ptr()) });
            assert!(!unsafe { sys::mlx_array_is_available(s.as_raw_ptr()) });
        }

        // 4. Batched graph-only N == 2 fallback to `run_per_lane` must also skip warmup eval.
        let mut ctx_fa = seed_context(&model, hidden);
        let mut ctx_fb = seed_context(&model, hidden);
        let mut fallback_view = UntracedTestTargetView {
            embedding: &embedding,
            fail_batched_logits: true,
        };
        let mut fb_refs = [&mut ctx_fa, &mut ctx_fb];
        let fb_out = model.propose_tree_lattice_arrays_batched_graph_only(
            &mut fallback_view,
            &mut fb_refs,
            &[7, 8],
            block_len,
        );
        assert_eq!(fb_out.len(), 2);
        assert!(!model.compiled.prepared.load(Ordering::Relaxed));
        for pair in fb_out {
            let (c, s) = pair.unwrap();
            assert!(!unsafe { sys::mlx_array_is_available(c.as_raw_ptr()) });
            assert!(!unsafe { sys::mlx_array_is_available(s.as_raw_ptr()) });
        }

        // 5. Regular non-graph-only propose still warms up on GPU (`mlx_default_device() == 1`).
        let mut ctx_warm = seed_context(&model, hidden);
        let (cw, sw) = model
            .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_warm, 9, block_len)
            .unwrap();
        if unsafe { sys::mlx_default_device() } == 1 {
            assert!(model.compiled.prepared.load(Ordering::Relaxed));
            assert!(unsafe { sys::mlx_array_is_available(cw.as_raw_ptr()) });
            assert!(unsafe { sys::mlx_array_is_available(sw.as_raw_ptr()) });
        }
    }

    #[test]
    fn context_fusion_fingerprint_32_caches_and_matches_bytes() {
        let target_cfg = test_target_config();
        let model = tiny_dflash2_model_with_block(&target_cfg, 2).unwrap();
        assert!(model.fusion_fingerprint_32.get().is_none());

        let expected = model.context_fusion_fingerprint().unwrap();
        assert_eq!(expected.len(), 32);

        let fp1 = model.context_fusion_fingerprint_32().unwrap();
        assert_eq!(fp1.as_slice(), expected.as_slice());
        assert_eq!(model.fusion_fingerprint_32.get(), Some(&fp1));

        let fp2 = model.context_fusion_fingerprint_32().unwrap();
        assert_eq!(fp2, fp1);
    }

    #[test]
    fn propose_tree_lattice_arrays_graph_only_skips_warmup_eval() {
        let target_cfg = test_target_config();
        let block_len = 2;
        let mut model = tiny_dflash2_model_with_block(&target_cfg, block_len).unwrap();
        model.execution_policy = DraftExecutionPolicy::from_values(Some("1"), Some("1"));
        assert!(!model.compiled.prepared.load(Ordering::Relaxed));

        let mut embedding =
            Embedding::new(target_cfg.vocab_size as u32, target_cfg.hidden_size as u32).unwrap();
        let emb_w = MxArray::random_normal(
            &[target_cfg.vocab_size as i64, target_cfg.hidden_size as i64],
            0.0,
            0.02,
            Some(DType::BFloat16),
        )
        .unwrap();
        emb_w.eval();
        embedding.load_weight(&emb_w).unwrap();

        let hidden = target_cfg.hidden_size as i64;
        let mut ctx = seed_context(&model, hidden);
        let (cands, scores) = model
            .propose_tree_lattice_arrays_graph_only(&embedding, None, &mut ctx, 3, block_len)
            .unwrap();
        assert!(!model.compiled.prepared.load(Ordering::Relaxed));
        assert!(!unsafe { sys::mlx_array_is_available(cands.as_raw_ptr()) });
        assert!(!unsafe { sys::mlx_array_is_available(scores.as_raw_ptr()) });
        MxArray::eval_arrays(&[&cands, &scores]).unwrap();

        let mut ctx_warm = seed_context(&model, hidden);
        let (cw, sw) = model
            .propose_tree_lattice_arrays(&embedding, None, &mut ctx_warm, 4, block_len)
            .unwrap();
        if unsafe { sys::mlx_default_device() } == 1 {
            assert!(model.compiled.prepared.load(Ordering::Relaxed));
            assert!(unsafe { sys::mlx_array_is_available(cw.as_raw_ptr()) });
            assert!(unsafe { sys::mlx_array_is_available(sw.as_raw_ptr()) });
        }
    }

    #[test]
    fn append_taps_batched_store_multi_with_fused_returns_exact_per_lane_bf16_rows() {
        let target_cfg = test_target_config();
        let model = tiny_dflash2_model_with_block(&target_cfg, 2).unwrap();
        let hidden = target_cfg.hidden_size as i64;
        let num_taps = model.config.target_layers.len();

        // Empty batch returns empty Vec.
        let mut empty_lanes: Vec<(&mut DFlash2ContextCache, &[u32])> = Vec::new();
        assert!(
            model
                .append_taps_batched_store_multi_with_fused(&[], &mut empty_lanes)
                .unwrap()
                .is_empty()
        );

        let make_taps = |rows: i64, seed: f32| -> Vec<MxArray> {
            (0..num_taps)
                .map(|t| {
                    let vals: Vec<f32> = (0..(rows * hidden) as usize)
                        .map(|i| seed + ((i + t * 7) % 19) as f32 * 0.05)
                        .collect();
                    let a = MxArray::from_float32(&vals, &[1, rows, hidden])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    a.eval();
                    a
                })
                .collect()
        };

        // Solo (N == 1).
        let mut ctx_solo = seed_context(&model, hidden);
        let taps_solo = make_taps(3, 0.25);
        let expected_solo = model
            .fuse_context(&taps_solo)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .reshape(&[3, hidden])
            .unwrap();
        let solo_toks = [10u32, 11, 12];
        let mut solo_lanes = [(&mut ctx_solo, solo_toks.as_slice())];
        let solo_fused = model
            .append_taps_batched_store_multi_with_fused(&[taps_solo.as_slice()], &mut solo_lanes)
            .unwrap();
        assert_eq!(solo_fused.len(), 1);
        assert_eq!(solo_fused[0].dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            solo_fused[0].shape().unwrap().as_ref(),
            [3, hidden].as_slice()
        );
        assert_eq!(
            solo_fused[0].to_uint16_native().unwrap(),
            expected_solo.to_uint16_native().unwrap()
        );
        assert_eq!(ctx_solo.logical_len(), 5);

        // Multi-lane (N == 2, different keep lengths 2 and 4).
        let mut ctx_a = seed_context(&model, hidden);
        let mut ctx_b = seed_context(&model, hidden);
        let taps_a = make_taps(2, -0.5);
        let taps_b = make_taps(4, 1.0);
        let expected_a = model
            .fuse_context(&taps_a)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .reshape(&[2, hidden])
            .unwrap();
        let expected_b = model
            .fuse_context(&taps_b)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .reshape(&[4, hidden])
            .unwrap();
        let toks_a = [20u32, 21];
        let toks_b = [30u32, 31, 32, 33];
        let mut multi_lanes = [
            (&mut ctx_a, toks_a.as_slice()),
            (&mut ctx_b, toks_b.as_slice()),
        ];
        let multi_fused = model
            .append_taps_batched_store_multi_with_fused(
                &[taps_a.as_slice(), taps_b.as_slice()],
                &mut multi_lanes,
            )
            .unwrap();
        assert_eq!(multi_fused.len(), 2);
        assert_eq!(multi_fused[0].dtype().unwrap(), DType::BFloat16);
        assert_eq!(multi_fused[1].dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            multi_fused[0].shape().unwrap().as_ref(),
            [2, hidden].as_slice()
        );
        assert_eq!(
            multi_fused[1].shape().unwrap().as_ref(),
            [4, hidden].as_slice()
        );
        let max_diff = |a: &MxArray, b: &MxArray| -> f32 {
            a.to_float32()
                .unwrap()
                .iter()
                .zip(b.to_float32().unwrap().iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(max_diff(&multi_fused[0], &expected_a) < 1e-2);
        assert!(max_diff(&multi_fused[1], &expected_b) < 1e-2);
        assert_eq!(ctx_a.logical_len(), 4);
        assert_eq!(ctx_b.logical_len(), 6);
    }

    #[test]
    fn context_cache_restore_accepts_post_rollback_window_covering_depth() {
        use crate::models::qwen3_5::draft_context::DraftContextWindow;

        let target_cfg = test_target_config();
        let model = tiny_dflash2_model_with_block(&target_cfg, 2).unwrap();
        let hidden = model.config.hidden_size as u32;
        let ring_rows = (model.config.sliding_window as u32).saturating_sub(1);
        let guard_slots = ring_rows + 8;

        let total_rows = ring_rows + 6;
        let depth = total_rows - 4;
        let vals: Vec<f32> = (0..(total_rows * hidden) as usize)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let all_rows = MxArray::from_float32(&vals, &[i64::from(total_rows), i64::from(hidden)])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        all_rows.eval();
        let lineage: Vec<u32> = (0..depth).collect();

        // Exact-end window at `depth`.
        let mut exact_win = DraftContextWindow::new(hidden, guard_slots).unwrap();
        exact_win
            .store_rows(&all_rows.slice_axis(0, 0, i64::from(depth)).unwrap(), 0)
            .unwrap();
        let restored_exact = DFlash2ContextCache::restore(
            DFlash2ContextCache::new(&model.config),
            &model,
            &exact_win,
            &lineage,
        )
        .unwrap();

        // Post-rollback window with `window.end() > depth` and `window.begin() <= needed_first`.
        let mut rolled_win = DraftContextWindow::new(hidden, guard_slots).unwrap();
        rolled_win.store_rows(&all_rows, 0).unwrap();
        assert!(rolled_win.end() > depth);
        assert!(rolled_win.begin() <= depth.saturating_sub(ring_rows));
        let restored_rolled = DFlash2ContextCache::restore(
            DFlash2ContextCache::new(&model.config),
            &model,
            &rolled_win,
            &lineage,
        )
        .unwrap();
        assert_eq!(restored_rolled.logical_len(), depth as i32);
        assert_eq!(restored_rolled.token_history(), lineage.as_slice());
        for (a, b) in restored_exact
            .window_views()
            .into_iter()
            .zip(restored_rolled.window_views())
        {
            let (ak, av) = a.unwrap();
            let (bk, bv) = b.unwrap();
            assert_eq!(
                ak.to_uint16_native().unwrap(),
                bk.to_uint16_native().unwrap()
            );
            assert_eq!(
                av.to_uint16_native().unwrap(),
                bv.to_uint16_native().unwrap()
            );
        }

        // Window ending before `depth` must fail.
        let mut short_win = DraftContextWindow::new(hidden, guard_slots).unwrap();
        short_win
            .store_rows(&all_rows.slice_axis(0, 0, i64::from(depth - 1)).unwrap(), 0)
            .unwrap();
        assert!(
            DFlash2ContextCache::restore(
                DFlash2ContextCache::new(&model.config),
                &model,
                &short_win,
                &lineage,
            )
            .is_err()
        );

        // Wrapped window whose oldest needed rows were overwritten (`window.begin() > needed_first`) must fail.
        let mut tight_win = DraftContextWindow::new(hidden, ring_rows).unwrap();
        tight_win.store_rows(&all_rows, 0).unwrap();
        assert!(tight_win.end() > depth);
        assert!(tight_win.begin() > depth.saturating_sub(ring_rows));
        assert!(
            DFlash2ContextCache::restore(
                DFlash2ContextCache::new(&model.config),
                &model,
                &tight_win,
                &lineage,
            )
            .is_err()
        );
    }
}
