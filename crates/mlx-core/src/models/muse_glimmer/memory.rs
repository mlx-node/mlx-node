//! Unified [`MemoryPlan`] + [`Governor`] ledger + hybrid dynamic KV pool sizing
//! for Muse-Glimmer-30B.
//!
//! Muse-Glimmer's 52-layer hybrid decoder splits into two physical KV groups at
//! `block_size = 16` using vLLM [`PageLayout::default()`] (never KTM):
//! - Group 0: **13 Global (full-attention, NoPE) layers**, elastic extent-grown pool
//!   defaulting to **BF16** (`KvFormat::Bf16`, native trained precision) with
//!   `KvFormat::Int8` opt-in (~1.94× smaller), registered with the unified [`Governor`] ledger.
//! - Group 1: **39 SWA (`sliding_window = 2048`) layers** in **BF16**, bounded
//!   extent-grown pool whose max blocks scale linearly with concurrent `lanes`
//!   so multi-lane scheduling at full window never exhausts Group 1.

#![cfg_attr(not(feature = "test-hooks"), allow(dead_code))]

use mlx_paged_attn::metal::MetalDtype;
use napi::bindgen_prelude::{Error, Result};

use crate::array::DType;
use crate::disk_tier::CacheDisk;
use crate::engine::memory_plan::{
    KV_PAGE_TOKENS, KvLayout, LaneShape, LiveMemory, Margin, MemoryFootprint, MemoryPlan,
    PlanError, PoolInput, SPECULATIVE_SCRATCH_TOKENS, check_max_context, decode_share_option,
    lane_ceiling_for_physical_memory, max_memory_option,
    resolve_kv_format as resolve_kv_format_shared, select_max_lanes_preserving_window,
};
use crate::models::qwen3_5::dflash2::DFlash2Config;
use crate::models::qwen3_5::draft_context::DraftContextWindow;
use crate::transformer::{Activations, KVCacheDType, KvFormat};

use super::config::{LayerKind, MuseGlimmerConfig};

/// Concurrent decode lane cap at or above 256 GB physical RAM.
const LARGE_MACHINE_LANES: usize = 8;

/// Default page size (tokens per block) for Muse-Glimmer.
///
/// `block_size = 16` unlocks both Metal
/// `paged_attention_grouped_{bfloat16,int8}_hs128_bs16_striped` and
/// `paged_prefill_attention_{bf16,q8,q8q}_split_g16_d128`, and matches existing
/// Muse-Glimmer cold-sidecar and KV tests.
pub const MUSE_PAGED_BLOCK_SIZE: u32 = 16;

/// Target bytes per extent growth step for Muse-Glimmer's extent-grown KV pools (128 MiB).
pub const MUSE_EXTENT_TARGET_BYTES: u64 = 128 << 20;

/// Fixed little-endian header prefix of the optional `DraftContextWindow` span in a
/// StateDisk blob: `[valid_flag: u32, window_begin: u32]`.
pub const DRAFT_WINDOW_HEADER_BYTES: u64 = 8;

/// Resolved GPU/KV/scheduler plan derived from [`MemoryPlan`] after weight materialization.
#[derive(Debug, Clone)]
pub struct MuseGlimmerPoolPlan {
    pub memory_plan: MemoryPlan,
    /// Group 0 (Global full-attention) KV format: `KvFormat::Bf16` default, `KvFormat::Int8` opt-in.
    pub kv_format: KvFormat,
    pub block_size: u32,
    pub max_chunk: u32,
    pub lanes: usize,
    /// Group 0 (13 Global layers) shrink runway floor, upfront initial pool blocks,
    /// max ceiling, extent quantum, and block size.
    pub global_runway_blocks: u32,
    pub global_initial_blocks: u32,
    pub global_max_blocks: u32,
    pub global_extent_blocks: u32,
    pub global_bytes_per_block: u64,
    /// Group 1 (39 SWA layers, BF16) shrink runway floor, upfront initial pool blocks,
    /// max ceiling, extent quantum, and block size.
    pub swa_runway_blocks: u32,
    pub swa_initial_blocks: u32,
    pub swa_max_blocks: u32,
    pub swa_extent_blocks: u32,
    pub swa_bytes_per_block: u64,
    /// Effective maximum context tokens per turn.
    pub effective_window_tokens: u32,
    /// Host state staging bytes reserved for StateDisk (`0` when SSD cache is off).
    pub state_staging_bytes: u64,
}

/// Number of Global (full-attention, NoPE) layers (`13` on Muse-Glimmer-30B).
pub fn full_layer_count(config: &MuseGlimmerConfig) -> usize {
    config
        .text_config
        .layer_kinds
        .iter()
        .filter(|kind| **kind == LayerKind::Full)
        .count()
}

/// Number of Sliding-Window Attention layers (`39` on Muse-Glimmer-30B).
pub fn sliding_layer_count(config: &MuseGlimmerConfig) -> usize {
    config
        .text_config
        .layer_kinds
        .iter()
        .filter(|kind| **kind == LayerKind::Sliding)
        .count()
}

/// Default maximum rows per in-place paged prefill chunk (`2048` on Metal, `4096` on CUDA,
/// honoring `MLX_PAGED_PREFILL_CHUNK_SIZE` when set to a smaller positive cap).
pub fn default_prefill_chunk_rows() -> u32 {
    u32::try_from(crate::models::forward::paged_prefill_chunk_rows())
        .unwrap_or(2048)
        .max(1)
}

/// Convert Group 0's [`KvFormat`] to [`MetalDtype`] (`Int8` or `BFloat16`).
pub fn global_metal_dtype(kv_format: KvFormat) -> MetalDtype {
    match kv_format {
        KvFormat::Int8 => MetalDtype::Int8,
        KvFormat::Bf16 | KvFormat::Nvfp4 | KvFormat::Fp8 => MetalDtype::BFloat16,
    }
}

/// Convert Group 0's [`KvFormat`] to [`KVCacheDType`] for model-independent KV grouping specs.
pub fn global_spec_dtype(kv_format: KvFormat) -> KVCacheDType {
    match kv_format {
        KvFormat::Int8 => KVCacheDType::Int8,
        KvFormat::Bf16 | KvFormat::Nvfp4 | KvFormat::Fp8 => KVCacheDType::BFloat16,
    }
}

/// Maximum number of live physical SWA blocks captured at any block-aligned boundary.
///
/// Matches `read_sliding_raw_blocks_flat_for` exactly: for any positive block-aligned
/// `boundary = k * bs`, `first_live = boundary.saturating_sub(sw) / bs`, so
/// `live_blocks = k - first_live` reaches at most `div_ceil(sliding_window, block_size)`
/// (`128` at `sliding_window = 2048, block_size = 16`).
pub fn swa_window_blocks(config: &MuseGlimmerConfig, block_size: u32) -> u32 {
    let bs = block_size.max(1);
    let window = u32::try_from(config.text_config.sliding_window).unwrap_or(u32::MAX);
    if window == 0 {
        return 0;
    }
    window.div_ceil(bs)
}

/// Exact bytes of one physical KV block across `num_layers` layers using vLLM
/// `PageLayout::default()` (no index plane; INT8 includes per-(token, head) f32 scale planes).
pub fn group_bytes_per_block(
    config: &MuseGlimmerConfig,
    num_layers: usize,
    metal_dtype: MetalDtype,
    block_size: u32,
) -> Result<u64> {
    if num_layers == 0 {
        return Ok(0);
    }
    let layers = u32::try_from(num_layers)
        .map_err(|_| Error::from_reason("Muse-Glimmer KV group layer count overflows u32"))?;
    let kv_heads = u32::try_from(config.text_config.num_key_value_heads)
        .map_err(|_| Error::from_reason("Muse-Glimmer num_key_value_heads overflows u32"))?;
    let head_dim = u32::try_from(config.text_config.head_dim)
        .map_err(|_| Error::from_reason("Muse-Glimmer head_dim overflows u32"))?;
    mlx_paged_attn::profile::bytes_per_block(layers, kv_heads, head_dim, block_size, metal_dtype)
        .map_err(|e| Error::from_reason(format!("Muse-Glimmer bytes_per_block failed: {e}")))
}

/// Exact byte size of one full Group 1 BF16 SWA trailing window
/// (`swa_window_blocks(config, block_size)` blocks across all 39 sliding layers).
///
/// Matches the maximum byte length returned by `read_sliding_raw_blocks_flat_for`:
/// on Muse-Glimmer-30B (`39` SWA layers, `2` KV heads, `head_dim = 128`, `bs = 16`, BF16),
/// this is `128 * 638,976 = 81,788,928` bytes (~78.0 MiB).
pub fn swa_window_blob_bytes(config: &MuseGlimmerConfig, block_size: u32) -> Result<u64> {
    let swa_layers = sliding_layer_count(config);
    if swa_layers == 0 {
        return Ok(0);
    }
    let swa_bpb = group_bytes_per_block(config, swa_layers, MetalDtype::BFloat16, block_size)?;
    let blocks = u64::from(swa_window_blocks(config, block_size));
    Ok(blocks.saturating_mul(swa_bpb))
}

/// Exact byte size of the optional `DraftContextWindow` span in a StateDisk blob:
/// `0` when no DFlash2 draft is attached, else
/// `DRAFT_WINDOW_HEADER_BYTES + DraftContextWindow::bytes(hidden_size, sliding_window)`.
pub fn draft_window_span_bytes(dflash2: Option<&DFlash2Config>) -> u64 {
    match dflash2 {
        Some(cfg) => {
            let width = u32::try_from(cfg.hidden_size).unwrap_or(u32::MAX);
            let slots = u32::try_from(cfg.sliding_window).unwrap_or(u32::MAX);
            DRAFT_WINDOW_HEADER_BYTES.saturating_add(DraftContextWindow::bytes(width, slots))
        }
        None => 0,
    }
}

/// Exact byte size of one content-keyed Muse-Glimmer state blob:
/// `[39 SWA(2048) trailing BF16 KV window]` plus optional
/// `[DraftContextWindow header + 4-bit ring]` when DFlash2 is attached.
pub fn state_blob_bytes_with_draft(
    config: &MuseGlimmerConfig,
    block_size: u32,
    dflash2: Option<&DFlash2Config>,
) -> Result<u64> {
    let swa = swa_window_blob_bytes(config, block_size)?;
    Ok(swa.saturating_add(draft_window_span_bytes(dflash2)))
}

/// Exact byte size of one content-keyed Muse-Glimmer state blob without a DFlash2 draft span.
pub fn state_blob_bytes(config: &MuseGlimmerConfig, block_size: u32) -> Result<u64> {
    state_blob_bytes_with_draft(config, block_size, None)
}

/// Compute the initial runway blocks and max ceiling blocks for Group 1 (39 SWA BF16 layers).
///
/// Scales Group 1's max capacity linearly with `lanes` — including per-lane prefill chunk
/// headroom — so concurrent paused prefills, deferred SWA pruning, and parked restores at
/// full sliding window never livelock Group 1:
/// - `runway = 1 + win_blocks + chunk_blocks + 4`
/// - `max_blocks = (1 + (win_blocks + chunk_blocks + 4) * lanes).max(runway)`
pub fn swa_pool_block_bounds(
    config: &MuseGlimmerConfig,
    block_size: u32,
    max_chunk: u32,
    lanes: usize,
) -> (u32, u32) {
    let swa_layers = sliding_layer_count(config);
    if swa_layers == 0 {
        return (0, 0);
    }
    let bs = block_size.max(1);
    let win_blocks = swa_window_blocks(config, bs).max(1);
    let chunk_blocks = max_chunk.max(bs).div_ceil(bs);
    let lanes_u32 = u32::try_from(lanes.max(1)).unwrap_or(u32::MAX);
    // Runway fits one full active sequence prefilling a chunk + 1 null sentinel + cushion.
    let per_lane = win_blocks.saturating_add(chunk_blocks).saturating_add(4);
    let runway = 1u32.saturating_add(per_lane);
    // Max fits `lanes` concurrent full windows + per-lane prefill chunk + lookahead + 1 null sentinel.
    let max_blocks = 1u32
        .saturating_add(per_lane.saturating_mul(lanes_u32))
        .max(runway);
    (runway, max_blocks)
}

/// Lane ceiling for a machine with `physical_bytes` of RAM:
/// up to 4 lanes below 256 GB, up to 8 lanes at or above 256 GB.
pub fn muse_lane_ceiling(physical_bytes: Option<u64>) -> usize {
    lane_ceiling_for_physical_memory(physical_bytes, LARGE_MACHINE_LANES)
}

/// Extent growth quantum (in blocks) for a KV pool with `bytes_per_block`, targeting
/// [`MUSE_EXTENT_TARGET_BYTES`] (128 MiB).
pub fn extent_growth_blocks(bytes_per_block: u64) -> u32 {
    if bytes_per_block == 0 {
        return 64;
    }
    MUSE_EXTENT_TARGET_BYTES
        .div_ceil(bytes_per_block)
        .clamp(16, u64::from(u32::MAX)) as u32
}

/// Conservative transient activation scratch (in bytes) for one prefill chunk of up to
/// `max_chunk` rows.
pub fn prefill_transient_bytes(config: &MuseGlimmerConfig, max_chunk: u32, _window: u32) -> u64 {
    let text = &config.text_config;
    let rows = u64::from(max_chunk.max(1));
    let d = text.hidden_size as u64;
    let mlp = text.intermediate_size as u64;
    let q_dim = (text.num_attention_heads as u64).saturating_mul(text.head_dim as u64);
    // Residual + pre/post norm activations (~4 BF16 tensors of [rows, hidden_size]),
    // Q/K/V/gate/attended scratch, dense SwiGLU gate/up/silu_mul (~3 BF16 [rows, intermediate]),
    // and split-K FP32 attention workspace.
    let residual_norm = rows.saturating_mul(d).saturating_mul(8);
    let qkv_gate = rows.saturating_mul(q_dim).saturating_mul(8);
    let swiglu = rows.saturating_mul(mlp).saturating_mul(6);
    let attn_ws = rows.saturating_mul(q_dim).saturating_mul(4);
    residual_norm
        .saturating_add(qkv_gate)
        .saturating_add(swiglu)
        .saturating_add(attn_ws)
        .max(64 << 20)
}

/// Conservative transient scratch (in bytes) for a batched `[lanes, 1]` decode step.
pub fn decode_transient_bytes(config: &MuseGlimmerConfig, lanes: usize) -> u64 {
    let text = &config.text_config;
    let rows = u64::try_from(lanes.max(1)).unwrap_or(u64::MAX);
    let d = text.hidden_size as u64;
    let mlp = text.intermediate_size as u64;
    let vocab = text.vocab_size as u64;
    rows.saturating_mul(
        d.saturating_mul(16)
            .saturating_add(mlp.saturating_mul(6))
            .saturating_add(vocab.saturating_mul(4)),
    )
    .max(16 << 20)
}

/// Parse and validate `kvFormat` load option (defaults to `KvFormat::Bf16`; accepts opt-in
/// `int8` when GPU paged is active; rejects `fp8`/`nvfp4` and rejects `int8` without paged).
pub fn resolve_kv_format(
    label: &str,
    requested: Option<&str>,
    gpu_paged: bool,
) -> Result<KvFormat> {
    let default_fmt = KvFormat::Bf16;
    resolve_kv_format_shared(
        &format!("{label} load"),
        requested,
        default_fmt,
        gpu_paged,
        || "int8 K/V requires the GPU block-paged backend; load with kvFormat 'bf16'".to_string(),
    )
}

/// Parse and validate `activations` load option (`'auto'` default on Metal, or `'bf16'`).
pub fn resolve_activations(label: &str, requested: Option<&str>) -> Result<Activations> {
    Activations::parse(requested, Activations::Auto)
        .map_err(|e| Error::from_reason(format!("{label} load: {e}")))
}

/// Parse and validate `maxMemoryBytes`.
pub fn resolve_max_memory(label: &str, raw: Option<i64>) -> Result<Option<u64>> {
    max_memory_option(label, raw)
}

/// Parse and validate `maxContextTokens`.
pub fn resolve_max_context(label: &str, raw: Option<i64>, trained: u32) -> Result<Option<u32>> {
    match raw {
        None => Ok(None),
        Some(v) if v <= 0 => Err(Error::from_reason(format!(
            "{label} load: maxContextTokens must be >= 1, got {v}"
        ))),
        Some(v) => {
            let requested = u32::try_from(v).map_err(|_| {
                Error::from_reason(format!("{label} load: maxContextTokens {v} overflows u32"))
            })?;
            if requested > trained {
                return Err(Error::from_reason(format!(
                    "{label} load: maxContextTokens {requested} exceeds trained context window {trained}"
                )));
            }
            Ok(Some(requested))
        }
    }
}

/// Parse and validate `decodeShare` (non-negative finite float, default `0.5`).
pub fn resolve_decode_share(label: &str, raw: Option<f64>) -> Result<f64> {
    decode_share_option(label, raw)
}

/// Evaluate Muse-Glimmer's unified [`MemoryPlan`] after weights are materialized.
///
/// Sizes:
/// - Group 0 (13 Global layers, `kv_format`: BF16 default or INT8 opt-in): elastic extent-grown pool
///   from a compact initial runway up to the dynamic budget remainder.
/// - Group 1 (39 SWA layers, BF16): bounded extent-grown pool sized linearly for `lanes`
///   concurrent sliding windows + per-lane prefill chunks + null sentinel.
/// - Concurrent lanes: searches from `max_lanes` down to `1`, preserving the one-lane context
///   window (lanes give way before context shrinks).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_muse_plan(
    label: &str,
    config: &MuseGlimmerConfig,
    kv_format: KvFormat,
    live: LiveMemory,
    max_memory_bytes: Option<u64>,
    max_context_tokens: Option<u32>,
    max_lanes: usize,
    cache_disk: CacheDisk,
    dflash2: Option<&DFlash2Config>,
) -> Result<MuseGlimmerPoolPlan> {
    if matches!(kv_format, KvFormat::Nvfp4 | KvFormat::Fp8) {
        return Err(Error::from_reason(format!(
            "{label} memory plan: {} kvFormat is not supported for Muse-Glimmer; use 'int8' or 'bf16'",
            kv_format.as_str()
        )));
    }
    let block_size = MUSE_PAGED_BLOCK_SIZE;
    let max_chunk = default_prefill_chunk_rows();
    let global_layers = full_layer_count(config);
    let swa_layers = sliding_layer_count(config);
    if global_layers == 0 {
        return Err(Error::from_reason(format!(
            "{label} memory plan: config has zero full-attention layers"
        )));
    }
    let global_bpb = group_bytes_per_block(
        config,
        global_layers,
        global_metal_dtype(kv_format),
        block_size,
    )?;
    let swa_bpb = group_bytes_per_block(config, swa_layers, MetalDtype::BFloat16, block_size)?;
    let state_staging_bytes = if cache_disk != CacheDisk::Off {
        state_blob_bytes_with_draft(config, block_size, dflash2)?
    } else {
        0
    };
    let per_lane_draft_bytes = dflash2.map_or(0, |cfg| {
        let width = u32::try_from(cfg.hidden_size).unwrap_or(u32::MAX);
        let slots = u32::try_from(cfg.sliding_window).unwrap_or(u32::MAX);
        DraftContextWindow::bytes(width, slots)
    });
    let trained = u32::try_from(config.text_config.max_position_embeddings)
        .unwrap_or(u32::MAX)
        .max(block_size);
    let effective_trained = max_context_tokens.map_or(trained, |req| req.min(trained));
    let kv_heads = i32::try_from(config.text_config.num_key_value_heads).map_err(|_| {
        Error::from_reason(format!(
            "{label} memory plan: num_key_value_heads overflows i32"
        ))
    })?;
    let head_dim = i32::try_from(config.text_config.head_dim)
        .map_err(|_| Error::from_reason(format!("{label} memory plan: head_dim overflows i32")))?;

    let eval_for_lanes =
        |lanes_u32: u32| -> std::result::Result<(MemoryPlan, u32, u32), PlanError> {
            let lanes_usize = lanes_u32 as usize;
            let (swa_runway, swa_max) =
                swa_pool_block_bounds(config, block_size, max_chunk, lanes_usize);
            let swa_max_bytes = u64::from(swa_max).saturating_mul(swa_bpb);
            let lanes_draft_bytes = u64::from(lanes_u32).saturating_mul(per_lane_draft_bytes);

            let footprint = MemoryFootprint {
                working_set_bytes: live.working_set_bytes,
                max_memory_bytes,
                active_bytes: live.active_bytes,
                other_pool_bytes: live.registered_pool_bytes,
                staging_bytes: mlx_paged_attn::RESTORE_STAGING_BYTES,
                state_staging_bytes,
                draft_weights_bytes: 0,
                held_back_bytes: 0,
                margin: Margin::Ledger,
            };
            let layout = KvLayout::of(
                global_layers,
                kv_heads,
                head_dim,
                DType::BFloat16,
                kv_format,
            );
            // Convert KvLayout's 32-token runway pages into 16-token blocks so the runway
            // matches `plan_lane`'s minimum KV bytes exactly (~107 MiB INT8 / ~65 MiB BF16).
            let runway_tokens = layout.runway_pages().saturating_mul(KV_PAGE_TOKENS);
            let runway_blocks = runway_tokens
                .div_ceil(u64::from(block_size.max(1)))
                .max(64)
                .min(u64::from(u32::MAX)) as u32;
            let transient_fn = |window: u32| {
                prefill_transient_bytes(config, max_chunk, window)
                    .max(decode_transient_bytes(config, lanes_usize))
            };
            // Group 1 SWA pool ceiling + optional per-lane DFlash2 context windows live outside Group 0.
            let non_global_state = swa_max_bytes.saturating_add(lanes_draft_bytes);
            let state_fn = |_window: u32| non_global_state;
            let pool_input = PoolInput {
                shape: LaneShape {
                    trained: effective_trained,
                    lane_bytes: 0,
                    layout,
                    scratch_rows: SPECULATIVE_SCRATCH_TOKENS,
                    transient: &transient_fn,
                },
                bytes_per_block: global_bpb,
                layers: global_layers as u64,
                runway_blocks,
                explicit_mib: None,
                lane_in_pool: false,
                state: &state_fn,
            };
            let mut plan = MemoryPlan::evaluate(footprint, Some(pool_input))?;
            if let Some(ref mut pool) = plan.pool {
                pool.lanes = lanes_u32;
            }
            Ok((plan, swa_runway, swa_max))
        };

    let max_lanes_u32 = u32::try_from(max_lanes.max(1)).unwrap_or(u32::MAX);
    let ((memory_plan, swa_runway_blocks, swa_max_blocks), lanes_u32) =
        select_max_lanes_preserving_window(max_lanes_u32, eval_for_lanes, |(plan, _, _)| {
            plan.pool.as_ref().map(|p| p.lane.window.maximum())
        })
        .map_err(|e| Error::from_reason(e.message(label)))?;
    let pool = memory_plan.pool.as_ref().ok_or_else(|| {
        Error::from_reason(format!("{label} memory plan: produced no KV pool plan"))
    })?;
    check_max_context(pool.lane.window, memory_plan.bound, max_context_tokens)
        .map_err(|e| Error::from_reason(e.message(label)))?;

    let effective_window_tokens = max_context_tokens
        .map_or(pool.lane.window.maximum(), |req| {
            req.min(pool.lane.window.maximum())
        })
        .max(block_size);
    let global_runway_blocks = pool.runway_blocks.max(1);
    let global_max_blocks = pool.max_blocks.max(global_runway_blocks).max(1);
    let global_extent_blocks = extent_growth_blocks(global_bpb).min(global_max_blocks);
    let effective_ws =
        max_memory_bytes.map_or(live.working_set_bytes, |m| m.min(live.working_set_bytes));
    // Scale Group 0's upfront initial pool size gently when the dynamic budget is generous
    // (preserving small-RAM hosts, tight budgets, and `global_runway_blocks` as the compact
    // pressure shrink floor) so multi-lane deep-context sessions avoid repeated GPU-drain grows.
    const GENEROUS_DYNAMIC_BUDGET_BYTES: u64 = 8 << 30;
    const HIGH_RAM_WORKING_SET_BYTES: u64 = 96 << 30;
    const HIGH_RAM_DYNAMIC_BUDGET_BYTES: u64 = 32 << 30;
    const MAX_GENTLE_INITIAL_BYTES: u64 = 1 << 30;
    const MAX_HIGH_RAM_INITIAL_BYTES: u64 = 4 << 30;
    let gentle_initial_cap = if effective_ws >= HIGH_RAM_WORKING_SET_BYTES
        && memory_plan.dynamic_budget_bytes >= HIGH_RAM_DYNAMIC_BUDGET_BYTES
    {
        MAX_HIGH_RAM_INITIAL_BYTES
    } else {
        MAX_GENTLE_INITIAL_BYTES
    };
    let dynamic_target_blocks =
        if global_bpb > 0 && memory_plan.dynamic_budget_bytes >= GENEROUS_DYNAMIC_BUDGET_BYTES {
            let target_bytes = gentle_initial_cap.min(memory_plan.dynamic_budget_bytes / 16);
            target_bytes
                .div_ceil(global_bpb)
                .min(u64::from(global_max_blocks / 4))
                .min(u64::from(u32::MAX)) as u32
        } else {
            0
        };
    let global_initial_blocks = pool
        .initial_blocks
        .max(dynamic_target_blocks)
        .max(global_runway_blocks)
        .min(global_max_blocks);
    // Pre-size Group 1 SWA upfront to full multi-lane capacity on 64 GB+ hosts with
    // generous dynamic budgets (keeping `swa_runway_blocks` as the pressure shrink floor
    // and compact OOM fallback while CUDA VMM clamping remains active via `runway < max`).
    const SWA_FULL_INITIAL_WORKING_SET_BYTES: u64 = 44 << 30;
    const SWA_FULL_INITIAL_DYNAMIC_BUDGET_BYTES: u64 = 16 << 30;
    let swa_initial_blocks = if swa_max_blocks > swa_runway_blocks
        && effective_ws >= SWA_FULL_INITIAL_WORKING_SET_BYTES
        && memory_plan.dynamic_budget_bytes >= SWA_FULL_INITIAL_DYNAMIC_BUDGET_BYTES
        && u64::from(swa_max_blocks).saturating_mul(swa_bpb) <= memory_plan.dynamic_budget_bytes / 8
    {
        swa_max_blocks
    } else {
        swa_runway_blocks
    };
    let swa_extent_blocks = if swa_max_blocks > 0 {
        extent_growth_blocks(swa_bpb).min(swa_max_blocks)
    } else {
        0
    };

    Ok(MuseGlimmerPoolPlan {
        memory_plan,
        kv_format,
        block_size,
        max_chunk,
        lanes: lanes_u32 as usize,
        global_runway_blocks,
        global_initial_blocks,
        global_max_blocks,
        global_extent_blocks,
        global_bytes_per_block: global_bpb,
        swa_runway_blocks,
        swa_initial_blocks,
        swa_max_blocks,
        swa_extent_blocks,
        swa_bytes_per_block: swa_bpb,
        effective_window_tokens,
        state_staging_bytes,
    })
}
