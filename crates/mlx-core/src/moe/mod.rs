//! Shared Mixture-of-Experts primitives: top-k routing, token dispatch, switch projections,
//! grouped Splash K-quant dispatch, and standard MoE weight normalization.
pub mod dispatch;
pub mod router;
pub(crate) mod splash;
pub mod switch;
#[allow(dead_code)]
pub(crate) mod weights;

pub(crate) use dispatch::{gather_sort, scatter_unsort};
pub use router::{
    RouterConfig, RoutingMode, TopKRouter, sigmoid_biased_topk_from_logits, topk_from_logits,
};
pub use switch::{SwitchGLU, SwitchLinear, SwitchProj};
#[allow(unused_imports)]
pub(crate) use weights::{normalize_standard_moe_weights, split_moe_expert_suffix};
