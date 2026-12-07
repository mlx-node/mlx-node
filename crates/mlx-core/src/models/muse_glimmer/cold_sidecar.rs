//! SSD sidecar identity for Muse-Glimmer's paged sliding-attention group.
//!
//! The full-attention group owns the content-addressed K/V chain. A restore is
//! usable only when the sliding group has state at the same boundary, so its
//! live window is persisted as a co-keyed `SlidingWindow` sidecar.

use mlx_paged_attn::ColdSidecarPolicy;

use crate::models::gemma4::sliding_sidecar::{SlidingSidecarGeometry, policy_for_geometry};

use super::config::{LayerKind, MuseGlimmerConfig};

const ANCHOR_RATIO: u32 = 4;
const MAX_ANCHORS: usize = 5;

pub(crate) fn geometry(config: &MuseGlimmerConfig) -> Option<SlidingSidecarGeometry> {
    let physical_layers = u32::try_from(
        config
            .text_config
            .layer_kinds
            .iter()
            .filter(|kind| **kind == LayerKind::Sliding)
            .count(),
    )
    .ok()?;
    let window = u32::try_from(config.text_config.sliding_window).ok()?;
    let kv_heads = u32::try_from(config.text_config.num_key_value_heads).ok()?;
    let head_dim = u32::try_from(config.text_config.head_dim).ok()?;
    if physical_layers == 0 || window == 0 || kv_heads == 0 || head_dim == 0 {
        return None;
    }
    Some(SlidingSidecarGeometry {
        window,
        physical_layers,
        kv_heads,
        head_dim,
    })
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub struct ColdSidecarGeometry {
    pub window: u32,
    pub physical_layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn geometry_for_test(config: &MuseGlimmerConfig) -> Option<ColdSidecarGeometry> {
    let g = geometry(config)?;
    Some(ColdSidecarGeometry {
        window: g.window,
        physical_layers: g.physical_layers,
        kv_heads: g.kv_heads,
        head_dim: g.head_dim,
    })
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn policy(config: &MuseGlimmerConfig) -> Option<ColdSidecarPolicy> {
    policy_inner(config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn policy(config: &MuseGlimmerConfig) -> Option<ColdSidecarPolicy> {
    policy_inner(config)
}

fn policy_inner(config: &MuseGlimmerConfig) -> Option<ColdSidecarPolicy> {
    policy_for_geometry(&geometry(config)?)
}

/// Stable block-aligned checkpoints retained while a turn is live.
///
/// Anchoring the ladder at zero makes the same sidecar reusable by later
/// prompts that share the prefix. Including the first block lets short chat
/// prompts benefit; deeper rungs cover the 128-block default SSD capture walk.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn anchor_rungs(block_size: u32) -> Vec<u32> {
    anchor_rungs_inner(block_size)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn anchor_rungs(block_size: u32) -> Vec<u32> {
    anchor_rungs_inner(block_size)
}

fn anchor_rungs_inner(block_size: u32) -> Vec<u32> {
    if block_size == 0 {
        return Vec::new();
    }
    let mut rungs = Vec::with_capacity(MAX_ANCHORS);
    let mut rung = block_size;
    for _ in 0..MAX_ANCHORS {
        rungs.push(rung);
        let Some(next) = rung.checked_mul(ANCHOR_RATIO) else {
            break;
        };
        rung = next;
    }
    rungs
}
