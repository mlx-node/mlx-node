//! Pure-Rust speculative verification tree builder and suffix-automaton prompt
//! lookup for Qwen3.8 + DFlash2 tree decoding.
//!
//! Ports Splash's proven components to Rust while matching our Wave B CUDA
//! kernel contracts (`mlx_gdn_prepare_tree_cuda`, `mlx_gdn_tree_step_cuda`,
//! `mlx_qk_norm_rope_kv_store_tree_cuda`, `mlx_sdpa_tc_tree_few_cuda`, and
//! `mlx_kv_compact_rows_cuda`):
//! - [`LookupIndex`]: online suffix automaton (SAM) finding the most recent
//!   earlier occurrence of the longest suffix in `[3, 64]` tokens.
//! - [`LookupAcceptance`]: Splash's trace-fitted acceptance prior table plus
//!   exponentially decayed online counts per `(length, depth, agreement)`.
//! - [`VerifyBudget`]: Splash's logistic acceptance calibration
//!   `logit(p) = slope * logit(q) + intercept[pos]` with damped-Newton MAP refit.
//! - [`build_verify_tree`]: best-first speculative tree (up to 16 nodes)
//!   combining the DFlash2 Markov selector lattice and the lookup chain, with
//!   parent-child probability capping, `(parent, token)` deduplication, and
//!   highest-probability-first DFS preorder renumbering.

// Wave B2 wires this module into `dflash2_decode.rs`; allow unused until then.
#![allow(dead_code)]

#[cfg(not(feature = "test-hooks"))]
mod budget;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod budget;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod cuda;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod cuda;
#[cfg(not(feature = "test-hooks"))]
mod lattice;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod lattice;
#[cfg(not(feature = "test-hooks"))]
mod sam;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod sam;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod sampled;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod sampled;
#[cfg(not(feature = "test-hooks"))]
mod tree;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod tree;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use budget::{BudgetAcceptance, BudgetLabel, VerifyBudget, logit_f64};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use budget::{BudgetLabel, VerifyBudget, logit_f64};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use lattice::DraftLattice;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use lattice::DraftLattice;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use sam::LookupMatchInfo;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use sam::{LookupAcceptance, LookupAgreement, LookupIndex};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use sam::{LookupAcceptance, LookupAgreement, LookupIndex};
pub use tree::VerifyTree;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use tree::{
    GreedyTreePlan, TreeCostModel, TreeDeviceViews, TreeWalkResult, build_verify_tree,
    build_verify_tree_cost_aware, plan_greedy_tree,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use tree::{
    GreedyTreePlan, TreeCostModel, TreeDeviceViews, TreeWalkResult, build_verify_tree,
    build_verify_tree_cost_aware, plan_greedy_tree, plan_greedy_tree_chances,
};

mod consts {
    /// Maximum nodes in one verification tree (root anchor + up to 15 speculative
    /// tokens). Fits in the `u32` ancestor bitmask and CUDA Wave B `T <= 16` limits.
    pub const MAX_TREE_NODES: usize = 16;

    /// Maximum lookup continuation length past the root anchor (depths `1..=15`).
    pub const MAX_LOOKUP_CHAIN: usize = 15;

    /// Maximum lookup continuation length for solo CUDA Chain-32 verify
    /// (`T = 17..=32`: root anchor + up to 31 SAM continuation tokens).
    pub const MAX_LOOKUP_CHAIN_32: usize = 31;

    /// Top-K candidates per DFlash2 draft proposal position.
    pub const DRAFT_CANDIDATES: usize = 16;

    /// Number of DFlash2 draft proposal slots (`L = block_size - 1 = 7`, depths `1..=7`).
    pub const DRAFT_SLOTS: usize = 7;

    /// Maximum draft children expanded per tree parent (Splash `SPLASH_TREE_CHILDREN`).
    pub const MAX_BRANCH_CHILDREN: usize = 4;
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use consts::{
    DRAFT_CANDIDATES, DRAFT_SLOTS, MAX_BRANCH_CHILDREN, MAX_LOOKUP_CHAIN, MAX_LOOKUP_CHAIN_32,
    MAX_TREE_NODES,
};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use consts::{
    DRAFT_SLOTS, MAX_BRANCH_CHILDREN, MAX_LOOKUP_CHAIN, MAX_LOOKUP_CHAIN_32, MAX_TREE_NODES,
};
