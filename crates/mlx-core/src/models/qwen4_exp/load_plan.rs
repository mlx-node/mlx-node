//! The memory plan a Flash Next load serves its lanes from: the stores are
//! planned before any payload read (Splash `planStreamedMemory`), the lanes
//! after the load from what is resident (Splash `evaluateEngineMemoryPlan`).

use std::path::{Path, PathBuf};

use napi::{Error, Result};
use napi_derive::napi;

use crate::array::DType;
use crate::engine::memory_plan::{
    ContextBounds, KvLayout, LaneShape, LiveMemory, MemoryBound, MemoryFootprint, MemoryPlan,
    PoolInput, PoolPlan, RESIDENT_ALLOWANCE_TOKENS, SPECULATIVE_SCRATCH_TOKENS, StorePlan,
    StreamedInputs, StreamedPart, allowance_dynamic_bytes, check_max_context, hard_budget_bytes,
    max_memory_option, plan_streamed_store, resolve_kv_format_with_nvfp4, table_share_bytes,
};
use crate::transformer::KvFormat;

use super::config::Config;
use super::memory::{
    draft_hidden_row_bytes, draft_index_bytes_per_token, draft_state_bytes, prefill_scratch,
    row_state_bytes, state_bytes,
};
use crate::models::qwen3_5::dflash2::{DFlash2Config, dflash2_resident_bytes, read_dflash2_config};
use crate::models::qwen3_5::dflash2_state::store::lineage_bytes;

/// The Flash Next KV page (Splash `QwenHybridLayout::kvLayout`): K/V of the
/// attention layers in the load's format and the indexer's block keys beside
/// them (FP8 E4M3FN on macOS Metal `Int8` and CUDA `Nvfp4`, BF16 otherwise).
pub fn flash_next_layout(c: &Config) -> KvLayout {
    let index_dtype = super::paged::default_ram_index_dtype(c.kv_format);
    KvLayout::of(
        full_attention_layers(c),
        c.num_key_value_heads as i32,
        c.head_dim as i32,
        DType::BFloat16,
        c.kv_format,
    )
    .with_index(c.indexer_head_dim as u64)
    .with_fp8_index(index_dtype == mlx_paged_attn::metal::MetalDtype::Fp8E4M3)
}

/// The page format of a load: explicit `requested` (`kvFormat`), else
/// `MLX_QWEN4_KV_FORMAT` override, else `int8` on Metal (head_dim 128/256),
/// else `nvfp4` on Blackwell CUDA (`sm >= 12.0`) with paged BF16 QSA and
/// fast CUDA kernels enabled (not `exact`/`strict` plan), else `bf16`.
pub fn resolve_kv_format(label: &str, requested: Option<&str>, c: &Config) -> Result<KvFormat> {
    let env_override = if requested.is_none() {
        super::env_kv_format_override()
    } else {
        None
    };
    let effective = requested.or(env_override.as_deref());
    let has_metal = crate::accelerator::host_has_metal();
    let nvfp4_supported = !has_metal
        && crate::accelerator::cuda_ops_available()
        && super::paged_cuda_enabled()
        && super::paged_config_supported(c)
        && super::cuda_sm_supports_nvfp4_kv(crate::accelerator::caps().cuda_sm);
    resolve_kv_format_for_host(label, effective, c, has_metal, nvfp4_supported)
}

pub fn resolve_kv_format_for_metal(
    label: &str,
    requested: Option<&str>,
    c: &Config,
    has_metal: bool,
) -> Result<KvFormat> {
    resolve_kv_format_for_host(label, requested, c, has_metal, false)
}

pub fn resolve_kv_format_for_host(
    label: &str,
    requested: Option<&str>,
    c: &Config,
    has_metal: bool,
    nvfp4_supported: bool,
) -> Result<KvFormat> {
    let plan = super::precision::Plan::current();
    let cuda_fast_allowed = super::cuda_qwen4_fast_enabled_for(true) && !plan.is_exact();
    let int8_supported = has_metal && matches!(c.head_dim, 128 | 256);
    let nvfp4_geom_ok = !has_metal
        && nvfp4_supported
        && c.head_dim == 256
        && c.num_key_value_heads > 0
        && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        && (c.num_attention_heads / c.num_key_value_heads) <= 16
        && c.indexer_compress_ratio == 4
        && c.indexer_head_dim == 128
        && c.activation_bf16;
    let nvfp4_ok = nvfp4_geom_ok && cuda_fast_allowed;
    let default = if int8_supported {
        KvFormat::Int8
    } else if nvfp4_ok {
        KvFormat::Nvfp4
    } else {
        KvFormat::Bf16
    };
    resolve_kv_format_with_nvfp4(
        label,
        requested,
        default,
        int8_supported,
        nvfp4_ok,
        || {
            if !has_metal {
                "int8 KV pages require Metal; load with kvFormat 'bf16'".to_string()
            } else {
                format!(
                    "no int8 page kernels for head_dim {}; load with kvFormat 'bf16'",
                    c.head_dim
                )
            }
        },
        || {
            if nvfp4_geom_ok && !cuda_fast_allowed {
                "nvfp4 KV pages require fast CUDA QSA kernels (disabled under exact/strict \
                 precision plan or MLX_QWEN4_CUDA_FAST=0); load with kvFormat 'bf16'"
                    .to_string()
            } else {
                "nvfp4 KV pages require Blackwell CUDA (sm >= 12.0) with paged BF16 QSA \
                 (head_dim=256, indexer_head_dim=128, compress_ratio=4); load with kvFormat 'bf16'"
                    .to_string()
            }
        },
    )
}

pub fn full_attention_layers(c: &Config) -> usize {
    (0..c.num_hidden_layers).filter(|&i| !c.linear(i)).count()
}

/// Planned prefill chunk for `c`: honours CUDA's live tiled-prefill chunk
/// (`memory::planned_prefill_chunk`) when active, and otherwise uses Metal's
/// checkpoint-aware `prefill_chunk_for` (e.g. 4096/2048 for Qwen4-35B-A3B,
/// 1024 for Flash-Next).
fn planned_chunk_for(c: &Config) -> usize {
    let cuda = super::memory::planned_prefill_chunk(c);
    if cuda != super::MAX_PREFILL_CHUNK {
        cuda
    } else {
        super::prefill_chunk_for(c)
    }
}

/// One lane's transient for a `window`-token turn: one prefill chunk's
/// scratch at that context.
pub fn transient(c: &Config, window: u32) -> u64 {
    prefill_scratch(c, planned_chunk_for(c), window as usize)
}

/// Splash `servedFor` on `c`: YaRN past the native window, with the
/// startup line.
pub fn serve_context(label: &str, c: &mut Config, max_context: Option<u32>) -> Result<()> {
    c.rope_scaling = crate::nn::rope_scaling::RopeScaling::served_for(
        label,
        c.max_position_embeddings.min(u32::MAX as usize) as u32,
        c.rope_scaling,
        max_context,
    )?;
    if c.rope_scaling.yarn() {
        tracing::info!(
            "{label} {}",
            c.rope_scaling.startup_line(c.served_context_tokens())
        );
    }
    Ok(())
}

/// Splash `ServingRuntime::start` on the AR lane, the default turn.
#[allow(dead_code)]
pub(super) fn check_context(
    label: &str,
    plan: &MemoryPlan,
    max_context: Option<u32>,
) -> Result<()> {
    check_context_with_ssd_kv(label, plan, max_context, None)
}

/// Like [`check_context`], extending resident context bounds when an
/// [`SsdKvPlan`] is active.
pub fn check_context_with_ssd_kv(
    label: &str,
    plan: &MemoryPlan,
    max_context: Option<u32>,
    ssd_kv: Option<SsdKvPlan>,
) -> Result<()> {
    match plan.pool.as_ref() {
        Some(pool) => {
            let bounds = ContextBounds {
                window: pool.lane.window.window,
                resident: ssd_kv.map_or(pool.lane.window.resident, |s| {
                    s.virtual_window_tokens.max(pool.lane.window.resident)
                }),
            };
            check_max_context(bounds, plan.bound, max_context)
                .map_err(|error| Error::from_reason(error.message(label)))
        }
        None => Ok(()),
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static SSD_KV_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// RAII guard restoring the thread-local SSD KV override on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct SsdKvOverrideGuard(Option<bool>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for SsdKvOverrideGuard {
    fn drop(&mut self) {
        SSD_KV_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

/// Temporarily override `MLX_QWEN4_SSD_KV` on the current thread for tests
/// without mutating process environment variables.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ssd_kv_override(enabled: Option<bool>) -> SsdKvOverrideGuard {
    SsdKvOverrideGuard(SSD_KV_OVERRIDE.with(|cell| cell.replace(enabled)))
}

fn parse_ssd_kv_env(raw: Option<&str>) -> Option<bool> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        None
    } else if trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else if trimmed.eq_ignore_ascii_case("1")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else {
        tracing::warn!(
            "MLX_QWEN4_SSD_KV={trimmed:?} is unrecognized; expected 0/false/off, 1/true/on, or auto"
        );
        None
    }
}

fn ssd_kv_override() -> Option<bool> {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(enabled) = SSD_KV_OVERRIDE.with(std::cell::Cell::get) {
        return Some(enabled);
    }
    let raw = std::env::var("MLX_QWEN4_SSD_KV").ok();
    parse_ssd_kv_env(raw.as_deref())
}

/// Planned SSD-backed 4-token-block KV swap pool extending a physical KV
/// pool budget up to [`super::ssd_kv::SSD_KV_MAX_CONTEXT_TOKENS`] (256K) per
/// sequence and up to [`super::ssd_kv::SSD_KV_MAX_AGGREGATE_TOKENS`] (1M)
/// aggregate tokens across concurrent sequences without stealing any RAM from
/// routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsdKvPlan {
    pub format: super::ssd_kv::SsdKvFormat,
    pub virtual_window_tokens: u32,
    pub physical_window_tokens: u32,
    pub aggregate_window_tokens: usize,
    pub max_concurrent_lanes: usize,
    pub num_layers: usize,
    pub hot_slots_per_layer: u32,
    pub index_bytes: u64,
    pub scale_sidecar_bytes: u64,
    pub budget_bytes: u64,
}

/// Resolve the [`super::ssd_kv::SsdKvFormat`] supported for `c` on the target
/// accelerator (`Int8` on macOS Metal, `Nvfp4` or `Bf16` on fast paged CUDA).
pub fn ssd_kv_format_for_config(c: &Config, has_metal: bool) -> Option<super::ssd_kv::SsdKvFormat> {
    if cfg!(target_os = "macos") && has_metal && !crate::accelerator::cuda_ops_available() {
        return match c.kv_format {
            KvFormat::Int8 => Some(super::ssd_kv::SsdKvFormat::Int8),
            _ => None,
        };
    }
    if !has_metal
        && crate::accelerator::cuda_ops_available()
        && super::paged_cuda_enabled()
        && super::cuda_paged_qsa_sm_supported()
        && super::cuda_qwen4_fast_enabled()
    {
        return match c.kv_format {
            KvFormat::Nvfp4 => Some(super::ssd_kv::SsdKvFormat::Nvfp4),
            KvFormat::Bf16 => Some(super::ssd_kv::SsdKvFormat::Bf16),
            _ => None,
        };
    }
    None
}

/// Whether `c` and the load's runtime configuration are eligible for SSD-backed
/// KV streaming:
/// - macOS unified-memory Metal: compiled QSA kernels, disk tier enabled, no
///   native MTP head, Int8 KV, BF16 activations, 16/24 Q heads + 2 KV heads.
/// - CUDA: fast paged QSA kernels (`sm >= 12.0` for NVFP4 or supported SM for
///   BF16), disk tier enabled, BF16 activations, 2 KV heads, GQA <= 16,
///   head_dim=256, indexer_compress_ratio=4, indexer_n_heads=4,
///   indexer_head_dim=128. Allows `has_mtp == true` (normal VRAM turns keep
///   full MTP; exclusive SSD-KV turns gracefully bypass MTP and run AR).
pub fn ssd_kv_eligible_config(c: &Config, has_mtp: bool, disk: bool, has_metal: bool) -> bool {
    if ssd_kv_override() == Some(false) {
        return false;
    }
    let Some(format) = ssd_kv_format_for_config(c, has_metal) else {
        return false;
    };
    if format == super::ssd_kv::SsdKvFormat::Int8 {
        return disk
            && !has_mtp
            && c.activation_bf16
            && matches!(c.num_attention_heads, 16 | 24)
            && c.num_key_value_heads == 2
            && c.head_dim == 256
            && c.indexer_compress_ratio == 4
            && c.indexer_n_heads == 4
            && c.indexer_head_dim == 128
            && full_attention_layers(c) > 0
            && crate::engine::persistence::compiled_forward_backend_available()
            && mlx_paged_attn::ssd_kv_planes::is_supported()
            && super::memory::metal_tiled_qsa_native_supported(c)
            && crate::kernels::qwen4::metal::sparse_qsa_varpage_supported();
    }
    disk && c.activation_bf16
        && c.num_key_value_heads == 2
        && c.head_dim == 256
        && c.indexer_compress_ratio == 4
        && c.indexer_n_heads == 4
        && c.indexer_head_dim == 128
        && c.num_attention_heads > 0
        && c.num_attention_heads.is_multiple_of(2)
        && (c.num_attention_heads / 2) <= 16
        && (1..=512).contains(&(c.indexer_budget / c.indexer_compress_ratio))
        && full_attention_layers(c) > 0
        && mlx_paged_attn::SsdKvPlanes::is_supported_for(format)
}

impl SsdKvPlan {
    /// Resolve an [`SsdKvPlan`] from an already-sized physical [`PoolPlan`].
    /// Returns `None` when SSD KV is ineligible, when physical RAM already
    /// covers the target window (unless explicitly forced via
    /// `MLX_QWEN4_SSD_KV=1` together with `MLX_QWEN4_SSD_KV_HOT_SLOTS`), or
    /// when the pool budget cannot fit the index pages, staging reserve, and
    /// minimum hot slots per layer.
    pub fn resolve(
        c: &Config,
        pool_plan: &PoolPlan,
        has_mtp: bool,
        disk: bool,
        max_context: Option<u32>,
        has_metal: bool,
    ) -> Option<Self> {
        if !ssd_kv_eligible_config(c, has_mtp, disk, has_metal) {
            return None;
        }
        let format = ssd_kv_format_for_config(c, has_metal)?;
        let mut physical_window_tokens = pool_plan.lane.window.maximum();
        let cap = max_context.unwrap_or_else(|| c.served_context_tokens());
        let virtual_window_tokens = c
            .served_context_tokens()
            .min(cap)
            .min(super::ssd_kv::SSD_KV_MAX_CONTEXT_TOKENS);
        let env_hot_slots = std::env::var("MLX_QWEN4_SSD_KV_HOT_SLOTS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u32>().ok());
        let forced_spill = ssd_kv_override() == Some(true) && env_hot_slots.is_some();
        if !forced_spill && physical_window_tokens >= virtual_window_tokens {
            return None;
        }
        let num_layers = full_attention_layers(c);
        let budget_bytes =
            u64::from(pool_plan.max_blocks).saturating_mul(pool_plan.bytes_per_block);
        let staging = super::ssd_kv::SSD_KV_WRITE_STAGING_BUDGET_BYTES;
        let bytes_per_slot_all_layers =
            (num_layers as u64).saturating_mul(format.record_bytes() as u64);
        if bytes_per_slot_all_layers == 0 {
            return None;
        }
        let topk =
            (c.indexer_budget / c.indexer_compress_ratio.max(1)).min(u32::MAX as usize) as u32;
        let tile_rows: u32 = if format == super::ssd_kv::SsdKvFormat::Int8 {
            if c.num_attention_heads == 16 { 4 } else { 8 }
        } else if c.num_attention_heads <= 16 {
            4
        } else {
            5
        };
        let min_tile_slots = tile_rows.saturating_mul(topk.saturating_add(1));
        let min_hot_slots = super::ssd_kv::SSD_KV_MIN_HOT_SLOTS_PER_LAYER.max(min_tile_slots);

        let (
            aggregate_window_tokens,
            max_concurrent_lanes,
            index_bytes,
            scale_sidecar_bytes,
            hot_slots_per_layer,
        ) = if format == super::ssd_kv::SsdKvFormat::Int8 {
            let index_dtype = super::ssd_kv::default_ssd_kv_index_dtype();
            let index_page_bytes = match index_dtype {
                mlx_paged_attn::metal::MetalDtype::Fp8E4M3 => {
                    super::ssd_kv::SSD_KV_INDEX_PAGE_BYTES_FP8 as u64
                }
                _ => super::ssd_kv::SSD_KV_INDEX_PAGE_BYTES_BF16 as u64,
            };
            let slab_blocks = super::ssd_kv::SSD_KV_SLAB_BLOCKS;
            let slab_tokens = slab_blocks.saturating_mul(super::ssd_kv::SSD_KV_PAGE_TOKENS);
            let slab_idx_pages = slab_blocks / super::ssd_kv::SSD_KV_INDEX_ROWS_PER_PAGE;
            let index_bytes_per_slab = (num_layers as u64)
                .saturating_mul(slab_idx_pages as u64)
                .saturating_mul(index_page_bytes);
            let scale_bytes_per_slab = (num_layers as u64)
                .saturating_mul(slab_blocks as u64)
                .saturating_mul(super::ssd_kv::SSD_KV_SCALE_BYTES_PER_BLOCK as u64);
            let meta_bytes_per_slab = index_bytes_per_slab.saturating_add(scale_bytes_per_slab);

            let min_logical_blocks =
                virtual_window_tokens.div_ceil(super::ssd_kv::SSD_KV_PAGE_TOKENS as u32) as usize;
            let min_slabs = min_logical_blocks.div_ceil(slab_blocks).max(1);
            let max_aggregate_cap = super::MAX_LANES
                .saturating_mul(virtual_window_tokens as usize)
                .min(super::ssd_kv::SSD_KV_MAX_AGGREGATE_TOKENS as usize);
            let max_slabs = (max_aggregate_cap / slab_tokens).max(min_slabs);

            let base_index_bytes = (min_slabs as u64).saturating_mul(index_bytes_per_slab);
            let base_scale_bytes = (min_slabs as u64).saturating_mul(scale_bytes_per_slab);
            let base_meta_bytes = base_index_bytes.saturating_add(base_scale_bytes);
            let base_hot_kv_bytes =
                budget_bytes.checked_sub(base_meta_bytes.saturating_add(staging))?;
            let base_hot_slots =
                (base_hot_kv_bytes / bytes_per_slot_all_layers).min(u64::from(u32::MAX)) as u32;
            if base_hot_slots < min_hot_slots {
                return None;
            }

            // Scale aggregate virtual slab capacity beyond one sequence's window
            // using at most 10% of excess hot-KV budget above `min_hot_slots` when
            // the pool has comfortable headroom (>= 2x `min_hot_slots`). Tight
            // floor pools keep 100% of their hot slots on `min_slabs`.
            let aggregate_slabs = if base_hot_slots >= min_hot_slots.saturating_mul(2)
                && max_slabs > min_slabs
                && meta_bytes_per_slab > 0
            {
                let min_hot_bytes =
                    u64::from(min_hot_slots).saturating_mul(bytes_per_slot_all_layers);
                let excess_hot_bytes = base_hot_kv_bytes.saturating_sub(min_hot_bytes);
                let extra_meta_cap = excess_hot_bytes / 10;
                let extra_slabs = (extra_meta_cap / meta_bytes_per_slab)
                    .min((max_slabs - min_slabs) as u64) as usize;
                min_slabs.saturating_add(extra_slabs)
            } else {
                min_slabs
            };
            let aggregate_window_tokens = aggregate_slabs.saturating_mul(slab_tokens);
            let index_bytes = (aggregate_slabs as u64).saturating_mul(index_bytes_per_slab);
            let scale_sidecar_bytes = (aggregate_slabs as u64).saturating_mul(scale_bytes_per_slab);
            let hot_kv_bytes = budget_bytes.checked_sub(
                index_bytes
                    .saturating_add(scale_sidecar_bytes)
                    .saturating_add(staging),
            )?;
            let mut hot_slots_per_layer =
                (hot_kv_bytes / bytes_per_slot_all_layers).min(u64::from(u32::MAX)) as u32;
            if let Some(override_slots) = env_hot_slots {
                if override_slots < min_hot_slots {
                    tracing::warn!(
                        requested = override_slots,
                        clamped = min_hot_slots,
                        "MLX_QWEN4_SSD_KV_HOT_SLOTS below minimum tile slots; clamping up"
                    );
                }
                hot_slots_per_layer = hot_slots_per_layer.min(override_slots.max(min_hot_slots));
            }
            if hot_slots_per_layer < min_hot_slots {
                return None;
            }
            let slots_per_lane = (topk as usize).saturating_add(4).max(1);
            let max_concurrent_lanes =
                ((hot_slots_per_layer as usize) / slots_per_lane).clamp(1, super::MAX_LANES);
            (
                aggregate_window_tokens,
                max_concurrent_lanes,
                index_bytes,
                scale_sidecar_bytes,
                hot_slots_per_layer,
            )
        } else {
            let max_logical_blocks =
                virtual_window_tokens.div_ceil(super::ssd_kv::SSD_KV_PAGE_TOKENS as u32);
            let num_idx_pages =
                max_logical_blocks.div_ceil(super::ssd_kv::SSD_KV_INDEX_ROWS_PER_PAGE as u32);
            let index_bytes = (num_layers as u64)
                .saturating_mul(u64::from(num_idx_pages))
                .saturating_mul(format.index_page_bytes() as u64);
            let hot_kv_bytes = budget_bytes.checked_sub(index_bytes.saturating_add(staging))?;
            let mut hot_slots_per_layer =
                (hot_kv_bytes / bytes_per_slot_all_layers).min(u64::from(u32::MAX)) as u32;
            if let Some(override_slots) = env_hot_slots {
                if override_slots < min_hot_slots {
                    tracing::warn!(
                        requested = override_slots,
                        clamped = min_hot_slots,
                        "MLX_QWEN4_SSD_KV_HOT_SLOTS below minimum tile slots; clamping up"
                    );
                }
                hot_slots_per_layer = hot_slots_per_layer.min(override_slots.max(min_hot_slots));
            }
            if hot_slots_per_layer < min_hot_slots {
                return None;
            }
            (
                virtual_window_tokens as usize,
                1,
                index_bytes,
                0,
                hot_slots_per_layer,
            )
        };
        if forced_spill && physical_window_tokens >= virtual_window_tokens {
            let forced_physical = hot_slots_per_layer
                .saturating_mul(super::ssd_kv::SSD_KV_PAGE_TOKENS as u32)
                .min(physical_window_tokens);
            if forced_physical >= virtual_window_tokens {
                return None;
            }
            physical_window_tokens = forced_physical;
        }
        Some(Self {
            format,
            virtual_window_tokens,
            physical_window_tokens,
            aggregate_window_tokens,
            max_concurrent_lanes,
            num_layers,
            hot_slots_per_layer,
            index_bytes,
            scale_sidecar_bytes,
            budget_bytes,
        })
    }
}

/// The pool lane: one cell and `state` held beside the pool, priced pages
/// from the runway, the served window.
pub fn pool_input<'a>(
    c: &Config,
    transient: &'a dyn Fn(u32) -> u64,
    state: &'a dyn Fn(u32) -> u64,
) -> PoolInput<'a> {
    let layout = flash_next_layout(c);
    PoolInput {
        shape: LaneShape {
            trained: c.served_context_tokens(),
            lane_bytes: row_state_bytes(c),
            layout,
            scratch_rows: SPECULATIVE_SCRATCH_TOKENS,
            transient,
        },
        bytes_per_block: layout.page_bytes(),
        layers: full_attention_layers(c) as u64,
        runway_blocks: layout.runway_pages().min(u64::from(u32::MAX)) as u32,
        explicit_mib: None,
        lane_in_pool: false,
        state,
    }
}

/// What an attached DFlash2 draft adds to a plan. Its weights are resident
/// before a load reads the process, so the plan finds them in the active
/// bytes and `weights` is only reported (an estimate adds them itself).
/// The lane holds one context (the draft follows one sequence), the layer
/// outputs a tapped pass keeps until it ends (1 BF16 stream for
/// `NextAttnMix`, `hc` BF16 streams for `StreamMean`), and the evaluated
/// taps kept between cycles (bounded by runtime tail-slicing to the ring
/// plus up to one [`super::MAX_PREFILL_CHUNK`] overhang).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftPrice {
    pub weights: u64,
    pub ring: u64,
    pub pass_taps: u64,
    pub kept_taps: u64,
}

impl DraftPrice {
    pub fn of(c: &Config, draft: &DFlash2Config, weights: u64) -> Self {
        let taps = draft.target_layers.len() as u64;
        let pass = planned_chunk_for(c) as u64;
        let ring_rows = draft.sliding_window.saturating_sub(1) as u64;
        let tap_row_bytes = if super::decoder::draft_reads_next_mix(c) {
            c.hidden_size as u64 * 2
        } else {
            draft_hidden_row_bytes(c)
        };
        let kept_overhang = pass.min(super::MAX_PREFILL_CHUNK as u64);
        Self {
            weights,
            ring: draft.kv_ring_bytes(),
            pass_taps: taps * pass * tap_row_bytes,
            kept_taps: taps * (ring_rows + kept_overhang) * c.hidden_size as u64 * 2,
        }
    }

    /// The draft's bytes in the one lane, whatever the window.
    pub fn lane(&self) -> u64 {
        self.ring
            .saturating_add(self.pass_taps)
            .saturating_add(self.kept_taps)
    }

    /// The price of the draft in `dir` for a target of config `c`, before
    /// it loads: its checkpoint file stands for its weights.
    pub fn of_checkpoint(label: &str, c: &Config, dir: &Path) -> Result<Self> {
        let refused = |reason: String| {
            Error::from_reason(format!(
                "{label}: the DFlash2 draft at {} does not serve this model: {reason}",
                dir.display()
            ))
        };
        let draft = read_dflash2_config(dir).map_err(|error| refused(error.reason))?;
        draft
            .validate_target(super::decoder::draft_target_shape_of(c))
            .map_err(|error| refused(error.reason))?;
        if super::decoder::draft_reads_next_mix(c)
            && let Some(&bad) = draft
                .target_layers
                .iter()
                .find(|&&layer| layer + 1 >= c.num_hidden_layers)
        {
            return Err(refused(format!(
                "NextAttnMix tap layer {bad} requires layer {} which is out of range for {}-layer target",
                bad + 1,
                c.num_hidden_layers
            )));
        }
        let weights = dflash2_resident_bytes(dir, &draft).map_err(|error| refused(error.reason))?;
        Ok(Self::of(c, &draft, weights))
    }
}

/// The lane's state besides the cell: with MTP weights, the draft history
/// every prefill keeps for a `W`-token turn (draft K/V and indexer keys of
/// every row, a full prefill window of hidden rows waiting) and an MTP
/// turn's verify snapshots, which grows with `W`; with a DFlash2 draft,
/// its lane. The lane is one and charged once (Splash
/// `evaluateEngineMemoryPlan` `availableForOneRequestKv`).
pub fn lane_state(c: &Config, has_mtp: bool, draft: DraftPrice) -> impl Fn(u32) -> u64 + '_ {
    move |window| {
        let mtp = if has_mtp {
            draft_state_bytes(c, u64::from(window))
                + u64::from(window) * draft_index_bytes_per_token(c)
                + planned_chunk_for(c) as u64 * draft_hidden_row_bytes(c)
        } else {
            0
        };
        mtp.saturating_add(draft.lane())
    }
}

/// The disk tier's host staging on a load with it on
/// (`MemoryFootprint::state_staging_bytes`): fixed, whatever the window.
pub fn state_staging(c: &Config, has_mtp: bool, disk: bool) -> u64 {
    if disk {
        super::memory::disk_staging_bytes(c, has_mtp)
    } else {
        0
    }
}

/// The rows a decoded-row cache holds for a 128K-token prompt (Splash
/// `tableShareBytes`): the PLE ids of every token and the token rows, decoded
/// BF16, beside the read staging.
#[cfg_attr(not(test), allow(dead_code))]
pub fn row_cache_share(c: &Config, read_staging: u64) -> StreamedPart {
    row_cache_share_with_resident_token(c, read_staging, false)
}

/// [`row_cache_share`] when `token_embd.weight` is pinned as a resident
/// quantized bank (`resident_token_embd = true`), dropping the 512 MiB decoded
/// token-row LRU share.
pub fn row_cache_share_with_resident_token(
    c: &Config,
    read_staging: u64,
    resident_token_embd: bool,
) -> StreamedPart {
    row_cache_share_with_options(c, read_staging, resident_token_embd, false)
}

/// [`row_cache_share`] with resident quantized `token_embd.weight`
/// (`resident_token_embd`) and inline Unix `PlePool`/`mmap` PLE decode
/// (`inline_ple`, dropping the decoded-row LRU PLE share).
pub fn row_cache_share_with_options(
    c: &Config,
    read_staging: u64,
    resident_token_embd: bool,
    inline_ple: bool,
) -> StreamedPart {
    let ple = if c.ple_layer_ids.is_empty() || inline_ple {
        0
    } else {
        let ids = ((c.ngram_size - 1) * c.heads_per_ngram) as u64;
        let row_bytes = (c.ple_embed_dim as u64 / ids.max(1)) * 2;
        table_share_bytes(ids, c.ngram_vocab_size_base, row_bytes)
    };
    let token = if resident_token_embd {
        0
    } else {
        table_share_bytes(1, c.vocab_size as u64, c.hidden_size as u64 * 2)
    };
    StreamedPart {
        all: ple.saturating_add(token).saturating_add(read_staging),
        minimum: read_staging,
    }
}

/// What a load holds before any payload read, from the descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadInventory {
    /// The store's weights besides the experts and rows: the hot set less
    /// the routed experts, and the MTP draft banks.
    pub store_fixed_bytes: u64,
    /// The vision tower, decoded on its first image (Splash
    /// `visionWeightsBytes`).
    pub vision_bytes: u64,
    pub experts: StreamedPart,
    pub rows: StreamedPart,
}

/// The store plan and the dynamic budget whose lanes hold the allowance of
/// `allowance_tokens` and, beside the pool, `states` bytes of stored prefix
/// states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreDecision {
    pub store: StorePlan,
    pub allowance: u64,
    pub allowance_tokens: u32,
    pub states: u64,
}

/// The stored states a store plan leaves room for: with per-32 INT8 GDN
/// recurrent state caching (~31 MiB/cell on Flash Next vs 110.3 MiB FP32),
/// reserving 10 states (~310 MiB, still smaller than the old 3-state FP32
/// 331 MiB reserve) keeps 8-10 warm prefix cells in RAM without shrinking the
/// KV window or regressing direct load admission.
pub const STORED_STATES: u64 = 10;

/// [`STORED_STATES`] states at `tokens` rows, priced as a publication checks
/// one (`Inner::room_for_state`): the cell, its draft part with the MTP head
/// at the larger of its sizes over the prefill windows (linear in the rows
/// the window drains, so at one of its ends), and its lineage.
pub fn states_reserve(c: &Config, has_mtp: bool, tokens: u32) -> u64 {
    let rows = tokens as usize;
    let state = |chunk: usize| state_bytes(c, rows as u64, chunk as u64, has_mtp);
    let one = state(planned_chunk_for(c))
        .max(state(1))
        .saturating_add(lineage_bytes(rows, rows / super::prefix_state::BLOCK_ROWS));
    STORED_STATES.saturating_mul(one)
}

/// Hard-budget margin below the reported device working set.
///
/// Metal (whose `recommendedMaxWorkingSetSize` already excludes the macOS OS
/// share) and unified-memory CUDA hosts (e.g. RTX Spark N1X 102.03 GiB pool
/// carved from 118.49 GiB physical RAM) both use `Margin::Ledger`
/// (`max(1 GiB, 2%)`, matching Splash) to avoid double-subtracting ~15% from
/// the working set. Discrete CUDA keeps `Margin::Unguarded`.
pub fn host_margin() -> crate::engine::memory_plan::Margin {
    let c = crate::accelerator::caps();
    if crate::accelerator::host_has_metal()
        || (crate::accelerator::host_has_cuda() && c.is_unified_memory)
    {
        crate::engine::memory_plan::Margin::Ledger
    } else {
        crate::engine::memory_plan::Margin::Unguarded
    }
}

/// Soft-skip an inline bundled `blk.{L}` MTP head on tight memory when no
/// DFlash2 draft is attached and MTP was not requested via an explicit
/// `auxiliaryModelPath`:
/// - If planning with inline MTP enabled does not achieve `store.whole == true`
///   (or fails), disable inline MTP and plan with `no_mtp_inventory`.
/// - Even when `store.whole == true`, if the projected effective context window
///   with inline MTP falls below `target_context_floor` (e.g. because `has_mtp`
///   disables SSD KV on 256K context or the inline MTP block crowds out KV
///   pages), compare against `no_mtp_inventory`; when dropping inline MTP
///   unlocks a valid plan or a strictly larger effective window while keeping
///   `store.whole == true`, disable inline MTP.
/// - When `store.whole == true` and the projected effective window already
///   meets `target_context_floor` (or dropping inline MTP does not improve it),
///   keep inline MTP enabled.
///
/// Returns `(decision, effective_has_mtp)`.
#[allow(clippy::too_many_arguments)]
pub fn plan_store_with_inline_mtp_policy(
    label: &str,
    c: &Config,
    base_inventory: &LoadInventory,
    no_mtp_inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    is_inline_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    margin: crate::engine::memory_plan::Margin,
) -> Result<(StoreDecision, bool)> {
    if !has_mtp || !is_inline_mtp || draft != DraftPrice::default() {
        let decision = plan_store_with_ssd_kv_policy(
            label,
            c,
            base_inventory,
            live,
            max_memory,
            max_context,
            has_mtp,
            disk,
            draft,
            margin,
        )?;
        return Ok((decision, has_mtp));
    }
    let target_context_floor = match max_context {
        Some(req) => c.served_context_tokens().min(req),
        None => c
            .served_context_tokens()
            .min(super::ssd_kv::SSD_KV_MAX_CONTEXT_TOKENS),
    };
    let project_effective_window =
        |inv: &LoadInventory, dec: &StoreDecision, mtp: bool| -> Option<u32> {
            let loaded = LiveMemory {
                active_bytes: live.active_bytes.saturating_add(inv.store_fixed_bytes),
                ..live
            };
            let held_back = dec
                .store
                .expert_cap_bytes
                .saturating_add(dec.store.row_cache_bytes)
                .saturating_add(vision_reserve_bytes(c, inv));
            let plan = plan_engine_with_margin(
                label,
                c,
                loaded,
                held_back,
                max_memory,
                mtp,
                disk,
                DraftPrice::default(),
                dec.states,
                margin,
            )
            .ok()?;
            let pool = plan.pool.as_ref()?;
            let ssd_kv = SsdKvPlan::resolve(
                c,
                pool,
                mtp,
                disk,
                max_context,
                crate::accelerator::host_has_metal(),
            );
            check_context_with_ssd_kv(label, &plan, max_context, ssd_kv).ok()?;
            let physical = pool.lane.window.maximum();
            Some(ssd_kv.map_or(physical, |s| s.virtual_window_tokens.max(physical)))
        };
    if let Ok(decision) = plan_store_with_ssd_kv_policy(
        label,
        c,
        base_inventory,
        live,
        max_memory,
        max_context,
        true,
        disk,
        DraftPrice::default(),
        margin,
    ) && decision.store.whole
    {
        let mtp_window = project_effective_window(base_inventory, &decision, true);
        if mtp_window.is_some_and(|w| w >= target_context_floor) {
            return Ok((decision, true));
        }
        if let Ok(no_mtp_decision) = plan_store_with_ssd_kv_policy(
            label,
            c,
            no_mtp_inventory,
            live,
            max_memory,
            max_context,
            false,
            disk,
            DraftPrice::default(),
            margin,
        ) {
            let no_mtp_window = project_effective_window(no_mtp_inventory, &no_mtp_decision, false);
            if matches!((mtp_window, no_mtp_window), (None, Some(_)))
                || matches!(
                    (mtp_window, no_mtp_window),
                    (Some(w_mtp), Some(w_no_mtp))
                        if no_mtp_decision.store.whole && w_no_mtp > w_mtp
                )
            {
                tracing::info!(
                    "{label}: soft-skipping inline MTP head to expand effective context window ({mtp_window:?} -> {no_mtp_window:?}, target_context_floor={target_context_floor})"
                );
                return Ok((no_mtp_decision, false));
            }
        }
        return Ok((decision, true));
    }
    tracing::info!(
        "{label}: soft-skipping inline MTP head on tight memory to preserve expert residency and context window"
    );
    let decision = plan_store_with_ssd_kv_policy(
        label,
        c,
        no_mtp_inventory,
        live,
        max_memory,
        max_context,
        false,
        disk,
        DraftPrice::default(),
        margin,
    )?;
    Ok((decision, false))
}

/// Like [`plan_store_with_margin`], preserving expert residency when SSD-backed
/// KV streaming can serve an explicit `max_context` up to
/// [`super::ssd_kv::SSD_KV_MAX_CONTEXT_TOKENS`] (256K):
/// - If planning at `Some(req)` already achieves `store.whole == true`, keep it
///   (abundant RAM holds both all experts and all `req` KV tokens in RAM).
/// - Otherwise, retry at `Some(RESIDENT_ALLOWANCE_TOKENS)` so experts never
///   lose RAM to an explicit `--max-context <= 256K` that SSD KV will serve.
#[allow(clippy::too_many_arguments)]
pub fn plan_store_with_ssd_kv_policy(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    margin: crate::engine::memory_plan::Margin,
) -> Result<StoreDecision> {
    let first = plan_store_with_margin(
        label,
        c,
        inventory,
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        margin,
    );
    let Some(req) = max_context else {
        return first;
    };
    if req <= RESIDENT_ALLOWANCE_TOKENS
        || req > super::ssd_kv::SSD_KV_MAX_CONTEXT_TOKENS
        || !ssd_kv_eligible_config(c, has_mtp, disk, crate::accelerator::host_has_metal())
    {
        return first;
    }
    if let Ok(decision) = first
        && decision.store.whole
    {
        return Ok(decision);
    }
    let capped_allowance = RESIDENT_ALLOWANCE_TOKENS.min(c.served_context_tokens());
    if let Ok(capped) = plan_store_with_margin(
        label,
        c,
        inventory,
        live,
        max_memory,
        Some(capped_allowance),
        has_mtp,
        disk,
        draft,
        margin,
    ) {
        let take_capped = match &first {
            Err(_) => true,
            Ok(orig) => {
                capped.store.whole || capped.store.expert_cap_bytes > orig.store.expert_cap_bytes
            }
        };
        if take_capped {
            return Ok(capped);
        }
    }
    first
}

/// Splash `planStreamedMemory` for a target that cannot spill: the KV
/// allowance of the requested context, else `min(trained,
/// kResidentAllowanceTokens)`, on the load's one lane (with MTP weights it
/// holds the MTP draft state) comes before the experts. The allowance holds
/// [`states_reserve`] of stored prefix states beside the pool as well: a
/// streamed store takes everything the allowance leaves, and a whole store's
/// pool grows into all its slack, so without the reserve neither leaves a
/// state room. A whole store whose slack is under the reserve streams.
#[cfg_attr(not(test), allow(dead_code))]
pub fn plan_store(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
) -> Result<StoreDecision> {
    plan_store_with_margin(
        label,
        c,
        inventory,
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        crate::engine::memory_plan::Margin::Unguarded,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn plan_store_with_margin(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    margin: crate::engine::memory_plan::Margin,
) -> Result<StoreDecision> {
    let plan = |states: u64| {
        plan_lanes_with_margin(
            label,
            c,
            inventory,
            live,
            max_memory,
            max_context,
            has_mtp,
            disk,
            draft,
            states,
            margin,
        )
    };
    let base = plan(0)?;
    let above = base
        .store
        .expert_cap_bytes
        .saturating_sub(inventory.experts.minimum);
    let states = states_reserve(c, has_mtp, base.allowance_tokens).min(above);
    if states == 0 {
        return Ok(base);
    }
    plan(states)
}

/// [`plan_store`] with `states` bytes beside the pool in the allowance.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::too_many_arguments)]
pub fn plan_lanes(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    states: u64,
) -> Result<StoreDecision> {
    plan_lanes_with_margin(
        label,
        c,
        inventory,
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        states,
        crate::engine::memory_plan::Margin::Unguarded,
    )
}

/// Total device memory held back for vision when a checkpoint carries vision
/// weights: the lazy projector weights (`inventory.vision_bytes`) plus the
/// bounded L1 vision feature cache (`vision_feature_cache_budget_bytes`). Zero
/// when the checkpoint has no vision weights.
pub fn vision_reserve_bytes(c: &Config, inventory: &LoadInventory) -> u64 {
    if inventory.vision_bytes == 0 {
        0
    } else {
        inventory
            .vision_bytes
            .saturating_add(super::media::vision_feature_cache_budget_bytes(c))
    }
}

/// [`plan_store_with_margin`] with `states` bytes beside the pool in the allowance.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_lanes_with_margin(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    states: u64,
    margin: crate::engine::memory_plan::Margin,
) -> Result<StoreDecision> {
    let transient = |window: u32| transient(c, window);
    let state = lane_state(c, has_mtp, draft);
    let pool = pool_input(c, &transient, &state);
    let lane = |dynamic: u64| pool.plan_at(dynamic).lane.window.maximum();
    let automatic = pool.shape.trained.min(RESIDENT_ALLOWANCE_TOKENS);
    let allowance_tokens = max_context.unwrap_or(automatic);
    let allowance = allowance_dynamic_bytes(&[&lane], allowance_tokens).saturating_add(states);
    let minimum_dynamic = pool.plan_at(0).lane.minimum_bytes;
    let hard = hard_budget_bytes(live.working_set_bytes, max_memory, margin);
    let fixed = live
        .active_bytes
        .saturating_add(live.registered_pool_bytes)
        .saturating_add(inventory.store_fixed_bytes)
        .saturating_add(vision_reserve_bytes(c, inventory))
        .saturating_add(state_staging(c, has_mtp, disk));
    let store = plan_streamed_store(&StreamedInputs {
        hard,
        bound: MemoryBound::of(max_memory, hard),
        fixed,
        allowance,
        minimum_dynamic,
        experts: inventory.experts,
        rows: inventory.rows,
    })
    .map_err(|error| Error::from_reason(error.message(label)))?;
    Ok(StoreDecision {
        store,
        allowance,
        allowance_tokens,
        states,
    })
}

/// Splash `evaluateEngineMemoryPlan` after the load: what is resident now,
/// with `held_back` bytes of the stores and the vision tower above it, and
/// the store decision's `states` held beside the pool, which the pool never
/// grows into.
#[cfg_attr(not(test), allow(dead_code))]
pub fn plan_engine(
    label: &str,
    c: &Config,
    live: LiveMemory,
    held_back: u64,
    max_memory: Option<u64>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    states: u64,
) -> Result<MemoryPlan> {
    plan_engine_with_margin(
        label,
        c,
        live,
        held_back,
        max_memory,
        has_mtp,
        disk,
        draft,
        states,
        crate::engine::memory_plan::Margin::Unguarded,
    )
}

/// Extra scheduled-state reserve held beside the KV pool on live CUDA loads
/// with a DFlash2 draft so the pool's `max_blocks` leaves room for all
/// `LANES` concurrent drafted lanes (their recurrent rows, KV rings, and kept
/// taps) at every pool size from runway up to `max_blocks`.
///
/// Kept at `0` on Metal, CPU, target-only loads, and default Metal-calibrated
/// unit tests (where `tiled_cuda_prefill_scratch_active()` is `false`).
pub fn cuda_multilane_draft_reserve(c: &Config, draft: DraftPrice) -> u64 {
    if super::memory::tiled_cuda_prefill_scratch_active()
        && !crate::accelerator::host_has_metal()
        && crate::accelerator::cuda_ops_available()
        && draft != DraftPrice::default()
    {
        let extra_lanes = super::LANES.saturating_sub(1) as u64;
        let per_extra_lane = row_state_bytes(c)
            .saturating_add(draft.ring)
            .saturating_add(draft.kept_taps);
        extra_lanes.saturating_mul(per_extra_lane)
    } else {
        0
    }
}

/// Extra Windows WDDM commit safety reserve held back from `dynamic_budget_bytes`
/// on live Windows CUDA loads so KV pool growth cannot push Windows
/// `FreeVirtualMemory` into WDDM commit exhaustion / driver deadlock.
///
/// Kept at `0` on macOS Metal, Linux, CPU, and default Metal-calibrated unit
/// tests (where `tiled_cuda_prefill_scratch_active()` is `false`).
pub fn cuda_windows_wddm_commit_reserve() -> u64 {
    if cfg!(target_os = "windows")
        && super::memory::tiled_cuda_prefill_scratch_active()
        && !crate::accelerator::host_has_metal()
        && crate::accelerator::cuda_ops_available()
    {
        3u64 << 30
    } else {
        0
    }
}

/// Exact initial physically resident bytes for a Flash Next paged KV pool of
/// `initial_blocks` (with VMM VA ceiling `max_blocks`), accounting for CUDA
/// VMM per-plane `gran_min` rounding when VMM is supported.
pub fn projected_initial_pool_resident_bytes(
    c: &Config,
    initial_blocks: u32,
    max_blocks: u32,
) -> u64 {
    if initial_blocks == 0 || max_blocks < initial_blocks {
        return 0;
    }
    let layers = full_attention_layers(c) as u32;
    if layers == 0 || c.indexer_compress_ratio == 0 {
        return 0;
    }
    let dtype = match c.kv_format {
        KvFormat::Int8 => mlx_paged_attn::metal::MetalDtype::Int8,
        KvFormat::Bf16 => mlx_paged_attn::metal::MetalDtype::BFloat16,
        KvFormat::Nvfp4 => mlx_paged_attn::metal::MetalDtype::Nvfp4,
        KvFormat::Fp8 => return 0,
    };
    let index_dtype = super::paged::default_ram_index_dtype(c.kv_format);
    let layout = mlx_paged_attn::PageLayout {
        values_token_major: true,
        index_rows: (32 / c.indexer_compress_ratio.max(1)) as u32,
        index_dimension: c.indexer_head_dim as u32,
        ..mlx_paged_attn::PageLayout::default()
    };
    let cfg = mlx_paged_attn::PagedAttentionConfig {
        block_size: 32,
        gpu_memory_mb: mlx_paged_attn::MIN_GPU_MEMORY_MB,
        head_size: c.head_dim as u32,
        num_kv_heads: c.num_key_value_heads as u32,
        num_layers: layers,
        max_seq_len: Some(c.served_context_tokens()),
        max_batch_size: Some(4),
    };
    mlx_paged_attn::LayerKVPool::projected_initial_resident_bytes_with_index_dtype(
        &cfg,
        initial_blocks,
        max_blocks,
        dtype,
        layout,
        index_dtype,
    )
    .unwrap_or_else(|_| u64::from(initial_blocks).saturating_mul(flash_next_layout(c).page_bytes()))
}

/// Verify that `plan.dynamic_budget_bytes` covers one lane's state, transient,
/// and the actual initial physical pool footprint `initial_resident_bytes`
/// (including CUDA VMM per-plane `gran_min` rounding above the logical runway).
pub fn check_initial_pool_resident_budget(
    label: &str,
    c: &Config,
    plan: &MemoryPlan,
    initial_resident_bytes: u64,
) -> Result<()> {
    let Some(pool) = plan.pool.as_ref() else {
        return Ok(());
    };
    let budgeted_runway = flash_next_layout(c)
        .runway_pages()
        .saturating_mul(pool.bytes_per_block);
    let extra_vmm_rounding = initial_resident_bytes.saturating_sub(budgeted_runway);
    if extra_vmm_rounding == 0 {
        return Ok(());
    }
    let required_dynamic = pool.lane.minimum_bytes.saturating_add(extra_vmm_rounding);
    if plan.dynamic_budget_bytes < required_dynamic {
        return Err(Error::from_reason(
            crate::engine::memory_plan::PlanError::KvPoolDoesNotFit {
                required: plan.fixed_bytes.saturating_add(required_dynamic),
                budget: plan.hard_budget_bytes,
                bound: plan.bound,
            }
            .message(label),
        ));
    }
    Ok(())
}

/// Pre-allocation admission check pricing CUDA VMM initial per-plane rounding
/// overhead for `plan.pool`.
pub fn validate_initial_pool_vmm_budget(label: &str, c: &Config, plan: &MemoryPlan) -> Result<()> {
    if cfg!(not(target_os = "macos")) && !super::paged_cuda_enabled() {
        return Ok(());
    }
    let Some(pool) = plan.pool.as_ref() else {
        return Ok(());
    };
    let projected = projected_initial_pool_resident_bytes(c, pool.runway_blocks, pool.max_blocks);
    check_initial_pool_resident_budget(label, c, plan, projected)
}

/// Resolve the upfront [`crate::engine::memory_plan::PoolPlan`] to allocate for
/// `plan`:
/// - On live CUDA hosts with zero-copy CUDA VMM (`cuMemMap` in-place growth),
///   sizes `initial_blocks` generously from dynamic headroom
///   (`>= 16 GiB -> 4 GiB`, `>= 8 GiB -> 2 GiB`, `>= 4 GiB -> 1 GiB`,
///   `< 4 GiB -> runway_blocks`, capped at `dynamic_budget_bytes / 4` and
///   `max_blocks`) to avoid multi-second mid-run Windows WDDM
///   `D3DKMTMakeResident` `poolGrow` freezes, falling back cleanly to
///   `runway_blocks` if its projected resident footprint exceeds
///   [`check_initial_pool_resident_budget`].
/// - Otherwise keeps scaled `initial_blocks` when its projected resident
///   footprint fits [`check_initial_pool_resident_budget`], or steps back
///   cleanly to `runway_blocks` (which [`validate_initial_pool_vmm_budget`]
///   already cleared).
pub fn fit_initial_pool_plan(
    label: &str,
    c: &Config,
    plan: &MemoryPlan,
) -> Option<crate::engine::memory_plan::PoolPlan> {
    let zero_copy_vmm = super::memory::tiled_cuda_prefill_scratch_active()
        && !crate::accelerator::host_has_metal()
        && crate::accelerator::cuda_ops_available()
        && super::paged_cuda_enabled()
        && unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() };
    fit_initial_pool_plan_with_zero_copy_vmm(label, c, plan, zero_copy_vmm)
}

/// Pure helper behind [`fit_initial_pool_plan`] taking `zero_copy_vmm`
/// explicitly so unit tests can verify both the headroom-scaled zero-copy CUDA
/// VMM initial sizing and the Metal/non-VMM scaled-initial-runway path
/// deterministically on any host.
pub fn fit_initial_pool_plan_with_zero_copy_vmm(
    label: &str,
    c: &Config,
    plan: &MemoryPlan,
    zero_copy_vmm: bool,
) -> Option<crate::engine::memory_plan::PoolPlan> {
    let pool = plan.pool?;
    if zero_copy_vmm {
        const GIB: u64 = 1u64 << 30;
        let headroom = plan.dynamic_budget_bytes;
        let target_bytes = if headroom >= 16 * GIB {
            4 * GIB
        } else if headroom >= 8 * GIB {
            2 * GIB
        } else if headroom >= 4 * GIB {
            GIB
        } else {
            0
        };
        let bpb = pool.bytes_per_block.max(1);
        let capped_bytes = target_bytes.min(headroom / 4);
        let target_blocks = (capped_bytes / bpb).min(u64::from(u32::MAX)) as u32;
        let initial_blocks = target_blocks
            .max(pool.runway_blocks)
            .min(pool.max_blocks)
            .max(1);
        if initial_blocks > pool.runway_blocks {
            let projected =
                projected_initial_pool_resident_bytes(c, initial_blocks, pool.max_blocks);
            if check_initial_pool_resident_budget(label, c, plan, projected).is_ok() {
                return Some(crate::engine::memory_plan::PoolPlan {
                    initial_blocks,
                    ..pool
                });
            }
        }
        return Some(crate::engine::memory_plan::PoolPlan {
            initial_blocks: pool.runway_blocks.min(pool.max_blocks).max(1),
            ..pool
        });
    }
    if pool.initial_blocks <= pool.runway_blocks {
        return Some(pool);
    }
    let projected = projected_initial_pool_resident_bytes(c, pool.initial_blocks, pool.max_blocks);
    if check_initial_pool_resident_budget(label, c, plan, projected).is_ok() {
        Some(pool)
    } else {
        Some(crate::engine::memory_plan::PoolPlan {
            initial_blocks: pool.runway_blocks,
            ..pool
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan_engine_with_margin(
    label: &str,
    c: &Config,
    live: LiveMemory,
    held_back: u64,
    max_memory: Option<u64>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    states: u64,
    margin: crate::engine::memory_plan::Margin,
) -> Result<MemoryPlan> {
    let transient = |window: u32| transient(c, window);
    let lane = lane_state(c, has_mtp, draft);
    let state = |window: u32| lane(window).saturating_add(states);
    let footprint = MemoryFootprint {
        working_set_bytes: live.working_set_bytes,
        max_memory_bytes: max_memory,
        active_bytes: live.active_bytes,
        other_pool_bytes: live.registered_pool_bytes,
        staging_bytes: 0,
        state_staging_bytes: state_staging(c, has_mtp, disk),
        draft_weights_bytes: draft.weights,
        held_back_bytes: held_back.saturating_add(cuda_windows_wddm_commit_reserve()),
        margin,
    };
    let plan = MemoryPlan::evaluate(footprint, Some(pool_input(c, &transient, &state)))
        .map_err(|error| Error::from_reason(error.message(label)))?;
    let extra = cuda_multilane_draft_reserve(c, draft);
    if extra > 0 {
        let state_with_extra = |window: u32| state(window).saturating_add(extra);
        if let Ok(reserved) = MemoryPlan::evaluate(
            footprint,
            Some(pool_input(c, &transient, &state_with_extra)),
        ) && reserved.pool.map(|p| p.lane.window.maximum())
            == plan.pool.map(|p| p.lane.window.maximum())
            && validate_initial_pool_vmm_budget(label, c, &reserved).is_ok()
        {
            return Ok(reserved);
        }
    }
    validate_initial_pool_vmm_budget(label, c, &plan)?;
    Ok(plan)
}

/// Minimum explicit `--max-memory` cap (`48 GiB`) required for automatic
/// unlocking above [`super::LANES`] (`4`) concurrent lanes on `>= 64 GiB`
/// Metal hosts. Tighter explicit budgets stay at [`super::LANES`] unless
/// `MLX_QWEN4_MAX_LANES` is explicitly set.
pub const AUTO_HIGH_LANES_MIN_MAX_MEMORY_BYTES: u64 = 48 << 30;

/// Resolve a Qwen4 load's concurrent scheduler lane capacity (`1..=MAX_LANES`)
/// from the host/env ceiling and settled [`MemoryPlan`].
///
/// - `< 64 GiB` hosts, non-Metal backends (`ceiling <= LANES`), and explicit
///   `MLX_QWEN4_MAX_LANES` overrides return `ceiling` directly.
/// - On `>= 64 GiB` Metal hosts (when `MLX_QWEN4_MAX_LANES` is unset):
///   - Tight explicit `--max-memory` budgets below `48 GiB` stay safely at
///     [`super::LANES`] (`4`).
///   - Otherwise steps down from `ceiling` (`8`) toward [`super::LANES`] (`4`)
///     until `lanes` concurrent recurrent states, speculative state (DFlash2
///     lane + extra rings/taps + per-lane verify scratch, or native-MTP draft
///     caches + draft index keys for all `lanes`), and per-lane KV working room
///     (up to 4,096 tokens/lane, floored at `pool.runway_blocks`, plus the
///     one-layer pool growth copy reserve when below `pool.max_blocks`) fit
///     comfortably within post-transient `dynamic_budget_bytes` while keeping
///     at least half of post-transient dynamic memory free for KV cache and
///     prefix states.
pub fn plan_max_lanes(
    c: &Config,
    plan: &MemoryPlan,
    draft: DraftPrice,
    has_mtp: bool,
    ceiling: usize,
    explicit_override: bool,
) -> usize {
    let ceiling = ceiling.clamp(1, super::MAX_LANES);
    if ceiling <= super::LANES || explicit_override {
        return ceiling;
    }
    if plan
        .footprint
        .max_memory_bytes
        .is_some_and(|cap| cap < AUTO_HIGH_LANES_MIN_MAX_MEMORY_BYTES)
    {
        return super::LANES;
    }
    let Some(pool) = plan.pool else {
        return super::LANES;
    };
    let avail = plan
        .dynamic_budget_bytes
        .saturating_sub(pool.lane.transient_bytes);
    let kv_tokens_per_lane = u64::from(pool.lane.window.maximum().min(4_096));
    let kv_blocks_per_lane = kv_tokens_per_lane.div_ceil(32);
    let full_layers = full_attention_layers(c).max(1) as u64;

    let has_draft = draft != DraftPrice::default();
    let per_lane_spec = if has_draft {
        // Matches `paged.rs::scheduled_state_candidate_bytes` on Metal:
        // every concurrent DFlash2 turn charges per-lane verify wave scratch.
        super::memory::verify_wave_scratch_bytes(c, super::decoder::DRAFT_VERIFY_ROWS)
    } else if has_mtp {
        // Matches `paged.rs::scheduled_state_candidate_bytes` for native MTP:
        // all `lanes` concurrent turns hold draft K/V + pooled draft index keys.
        draft_state_bytes(c, kv_tokens_per_lane).saturating_add(
            kv_tokens_per_lane.saturating_mul(super::memory::draft_index_bytes_per_token(c)),
        )
    } else {
        0
    };
    let reserved_draft = if has_draft { draft.lane() } else { 0 };
    let extra_draft = if has_draft {
        draft.ring.saturating_add(draft.kept_taps)
    } else {
        0
    };
    let per_lane_state = row_state_bytes(c).saturating_add(per_lane_spec);

    for lanes in (super::LANES + 1..=ceiling).rev() {
        let lanes_u64 = lanes as u64;
        let extra = (lanes - 1) as u64;
        let total_state = reserved_draft
            .saturating_add(lanes_u64.saturating_mul(per_lane_state))
            .saturating_add(extra.saturating_mul(extra_draft));
        let needed_kv_blocks = lanes_u64
            .saturating_mul(kv_blocks_per_lane)
            .max(u64::from(pool.runway_blocks));
        let total_kv = needed_kv_blocks.saturating_mul(pool.bytes_per_block);
        // Matches `paged.rs::build_pool_charge` + `PoolCharge::bytes()`:
        // whenever the pool sits below `max_blocks`, live admission charges a
        // one-layer growth copy reserve (`total_kv / full_layers`).
        let growth_copy = if needed_kv_blocks < u64::from(pool.max_blocks) {
            total_kv / full_layers
        } else {
            0
        };
        let required = total_state
            .saturating_add(total_kv)
            .saturating_add(growth_copy);
        if needed_kv_blocks <= u64::from(pool.max_blocks)
            && total_state <= avail / 2
            && required <= avail
        {
            return lanes;
        }
    }
    super::LANES
}

/// Splash plans the stores again with their loaded sizes (`storesPlan`): an
/// engine plan that leaves the lanes less than the allowance takes the
/// shortfall back from the store's held-back cap, which `lower` gives up
/// before any of it is allocated.
pub fn settle(
    engine: &dyn Fn(u64) -> Result<MemoryPlan>,
    held_back: u64,
    allowance: u64,
    lower: &mut dyn FnMut(u64) -> Result<bool>,
) -> Result<MemoryPlan> {
    let plan = engine(held_back)?;
    let shortfall = allowance.saturating_sub(plan.dynamic_budget_bytes);
    if shortfall == 0 || shortfall > held_back || !lower(shortfall)? {
        return Ok(plan);
    }
    engine(held_back - shortfall)
}

/// Run [`settle`], refusing any streamed expert-cap reduction while
/// `forbid_cap_reduction` is true (i.e. a unified-memory GGUF PLE pin is
/// held). When a shortfall would shrink streamed expert capacity under a
/// unified PLE pin, returns `Err` without lowering the cap so callers can
/// unpin the PLE and retry with the unchanged expert residency.
pub fn settle_preserving_unified_ple_pin(
    engine: &dyn Fn(u64) -> Result<MemoryPlan>,
    held_back: u64,
    allowance: u64,
    forbid_cap_reduction: bool,
    weights: &mut super::weights::Store,
) -> Result<MemoryPlan> {
    settle(engine, held_back, allowance, &mut |shortfall| {
        if forbid_cap_reduction {
            if weights.can_lower_store_cap(shortfall) {
                return Err(Error::from_reason(
                    "unified-memory pinned PLE would shrink streamed expert cache; release PLE pin before reducing expert residency",
                ));
            }
            return Ok(false);
        }
        weights.lower_store_cap(shortfall)
    })
}

/// Dry-run whether a host-pinned GGUF PLE table on unified memory (plus any
/// not-yet-reserved `extra_ple_unified` bytes) fits the current live engine
/// memory plan, satisfies `max_context` (with SSD KV when paged), and keeps
/// `dynamic_budget_bytes >= allowance` whenever `settle` could lower the
/// store cap (`!store_whole && held_back > 0`).
///
/// Unlike [`ple_pin_fits_engine_plan`], `extra_ple_unified == 0` does **not**
/// short-circuit to `true`, so callers can revalidate after
/// `Store::finish_gguf_ple_pin` when the pinned PLE bytes are already counted
/// inside `live.registered_pool_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn ple_pin_fits_current_live_plan(
    label: &str,
    c: &Config,
    live: LiveMemory,
    held_back: u64,
    vision_reserve: u64,
    extra_ple_unified: u64,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    states: u64,
    margin: crate::engine::memory_plan::Margin,
    use_paged: bool,
    store_whole: bool,
    allowance: u64,
) -> bool {
    let dry_held_back = held_back
        .saturating_add(vision_reserve)
        .saturating_add(extra_ple_unified);
    let Ok(dry_plan) = plan_engine_with_margin(
        label,
        c,
        live,
        dry_held_back,
        max_memory,
        has_mtp,
        disk,
        draft,
        states,
        margin,
    ) else {
        return false;
    };
    let Some(pool) = dry_plan.pool.as_ref() else {
        return false;
    };
    let dry_ssd_kv = if use_paged {
        SsdKvPlan::resolve(
            c,
            pool,
            has_mtp,
            disk,
            max_context,
            crate::accelerator::host_has_metal(),
        )
    } else {
        None
    };
    if check_context_with_ssd_kv(label, &dry_plan, max_context, dry_ssd_kv).is_err() {
        return false;
    }
    if let Some(req) = max_context {
        let physical = pool.lane.window.maximum();
        let effective_window =
            dry_ssd_kv.map_or(physical, |s| s.virtual_window_tokens.max(physical));
        if effective_window < req {
            return false;
        }
    }
    store_whole || held_back == 0 || dry_plan.dynamic_budget_bytes >= allowance
}

/// Dry-run whether reserving `candidate_ple_unified` bytes for a host-pinned
/// GGUF PLE table on unified memory still fits the engine memory plan,
/// satisfies `max_context` (with SSD KV when paged), and preserves streamed
/// expert slots (`dynamic_budget_bytes >= allowance` when `!store_whole`).
#[allow(clippy::too_many_arguments)]
pub fn ple_pin_fits_engine_plan(
    label: &str,
    c: &Config,
    live: LiveMemory,
    held_back: u64,
    vision_reserve: u64,
    candidate_ple_unified: u64,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    states: u64,
    margin: crate::engine::memory_plan::Margin,
    use_paged: bool,
    store_whole: bool,
    allowance: u64,
) -> bool {
    if candidate_ple_unified == 0 {
        return true;
    }
    ple_pin_fits_current_live_plan(
        label,
        c,
        live,
        held_back,
        vision_reserve,
        candidate_ple_unified,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        states,
        margin,
        use_paged,
        store_whole,
        allowance,
    )
}

/// Bounded wait budget per [`resolve_post_pin_plan`] /
/// [`release_overbudget_pinned_ple_before_settle`] call for cleared PLE tables
/// whose in-flight readers are finishing before final `PinnedPleReservation`
/// drop unregisters `CacheLimitCoordinator`.
const POST_PIN_RECLAMATION_WAIT_BUDGET: std::time::Duration = std::time::Duration::from_millis(500);

/// Revalidate a newly pinned unified-memory GGUF PLE table against the current
/// live memory snapshot BEFORE [`resolve_post_pin_plan`] / [`settle`] runs.
///
/// While `pool_growth_lock` was dropped to read the multi-GiB PLE table, a
/// sibling model may have grown its KV pool so that keeping the pinned PLE
/// would cause `settle` to compute `shortfall > 0` and permanently shrink the
/// streamed expert cache via `Store::lower_store_cap`, or fail planning /
/// `max_context`. If `fits_unchanged(weights)` is `false` (and stays `false`
/// after waiting up to [`POST_PIN_RECLAMATION_WAIT_BUDGET`] for any in-flight
/// sibling PLE reclamations to finish unregistering), this releases the pinned
/// PLE and waits for its reservation to unregister before `settle` runs.
///
/// Returns `true` if this store's pinned PLE was released.
pub fn release_overbudget_pinned_ple_before_settle<F>(
    weights: &mut super::weights::Store,
    mut fits_unchanged: F,
) -> bool
where
    F: FnMut(&super::weights::Store) -> bool,
{
    if weights.pinned_ple_bytes() == 0 {
        return false;
    }
    weights.wait_for_pending_ple_release();
    if weights.pinned_ple_bytes() == 0 {
        return false;
    }

    let mut wait_deadline: Option<std::time::Instant> = None;
    loop {
        let epoch_before = super::weights::pinned_ple_reclamation_epoch();
        if fits_unchanged(weights) {
            return false;
        }
        weights.wait_for_pending_ple_release();
        if weights.pinned_ple_bytes() == 0 {
            return false;
        }
        let now = std::time::Instant::now();
        let advanced = if super::weights::pinned_ple_reclamation_epoch() != epoch_before {
            let deadline =
                *wait_deadline.get_or_insert_with(|| now + POST_PIN_RECLAMATION_WAIT_BUDGET);
            now < deadline
        } else if super::weights::pending_ple_reclamations() == 0 {
            if super::weights::pinned_ple_reclamation_epoch() != epoch_before {
                let deadline =
                    *wait_deadline.get_or_insert_with(|| now + POST_PIN_RECLAMATION_WAIT_BUDGET);
                now < deadline
            } else {
                false
            }
        } else {
            let deadline =
                *wait_deadline.get_or_insert_with(|| now + POST_PIN_RECLAMATION_WAIT_BUDGET);
            match deadline.checked_duration_since(now) {
                Some(remaining) if !remaining.is_zero() => {
                    super::weights::wait_for_ple_reclamation_advance(epoch_before, remaining)
                        != epoch_before
                }
                _ => false,
            }
        };
        if !advanced {
            break;
        }
    }

    let released = weights.unpin_gguf_ple();
    weights.wait_for_pending_ple_release();
    released
}

/// Re-resolve the memory plan after `Store::finish_gguf_ple_pin`, rolling back
/// or invalidating and retrying whenever a releasable GGUF PLE pin fails
/// planning, reduces the requested context window, or is auto-released
/// concurrently (including waiting for in-flight sibling PLE reclamations to
/// unregister their `CacheLimitCoordinator` reservations while pending
/// reclamations remain within the wait budget).
pub fn resolve_post_pin_plan<T, FResolve, FNeedsUnpin>(
    weights: &mut super::weights::Store,
    mut resolve_plan: FResolve,
    plan_needs_ple_unpin: FNeedsUnpin,
) -> Result<T>
where
    FResolve: FnMut(&mut super::weights::Store) -> Result<T>,
    FNeedsUnpin: Fn(&T) -> bool,
{
    // Wait for any already-started synchronous clear on this store's PLE slot
    // so the initial plan sample never observes an already-cleared slot whose
    // `CacheLimitCoordinator` reservation has not finished unregistering.
    weights.wait_for_pending_ple_release();

    // Shared wait deadline initialized lazily on the first reclamation advance
    // or pending wait so sibling retries can span any number of sequential
    // releases within the 500 ms budget (every retry requires a strict
    // `pinned_ple_reclamation_epoch()` increment) without blocking when no
    // reclamation is pending.
    let mut wait_deadline: Option<std::time::Instant> = None;
    let mut wait_for_reclamation_advance = |weights: &super::weights::Store,
                                            since_epoch: u64,
                                            allow_after_deadline: bool|
     -> bool {
        weights.wait_for_pending_ple_release();
        let now = std::time::Instant::now();
        let already_advanced = if super::weights::pinned_ple_reclamation_epoch() != since_epoch {
            true
        } else if super::weights::pending_ple_reclamations() == 0 {
            if super::weights::pinned_ple_reclamation_epoch() != since_epoch {
                true
            } else {
                return false;
            }
        } else {
            false
        };
        if already_advanced {
            if allow_after_deadline {
                return true;
            }
            let deadline =
                *wait_deadline.get_or_insert_with(|| now + POST_PIN_RECLAMATION_WAIT_BUDGET);
            return now < deadline;
        }
        let deadline = *wait_deadline.get_or_insert_with(|| now + POST_PIN_RECLAMATION_WAIT_BUDGET);
        let Some(remaining) = deadline.checked_duration_since(now) else {
            return false;
        };
        if remaining.is_zero() {
            return false;
        }
        let after = super::weights::wait_for_ple_reclamation_advance(since_epoch, remaining);
        after != since_epoch
    };

    let mut own_unpin_retried = false;

    loop {
        let had_releasable_ple = weights.has_releasable_pinned_ple();
        let reclamation_epoch_before = super::weights::pinned_ple_reclamation_epoch();

        match resolve_plan(weights) {
            Ok(new_plan) => {
                let own_ple_released = had_releasable_ple && !weights.has_releasable_pinned_ple();
                let needs_unpin = plan_needs_ple_unpin(&new_plan);

                if !needs_unpin && !own_ple_released {
                    return Ok(new_plan);
                }

                if own_ple_released {
                    let _ = weights.unpin_gguf_ple();
                    if !own_unpin_retried
                        && wait_for_reclamation_advance(weights, reclamation_epoch_before, true)
                    {
                        own_unpin_retried = true;
                        continue;
                    }
                    return Ok(new_plan);
                }

                // `needs_unpin` is true and our own slot was not concurrently released.
                if wait_for_reclamation_advance(weights, reclamation_epoch_before, false) {
                    continue;
                }
                if !own_unpin_retried && weights.has_releasable_pinned_ple() {
                    let _ = weights.unpin_gguf_ple();
                    if wait_for_reclamation_advance(weights, reclamation_epoch_before, true) {
                        own_unpin_retried = true;
                        continue;
                    }
                }
                return Ok(new_plan);
            }
            Err(pin_err) => {
                let own_ple_released = had_releasable_ple && !weights.has_releasable_pinned_ple();
                if own_ple_released {
                    let _ = weights.unpin_gguf_ple();
                    if !own_unpin_retried
                        && wait_for_reclamation_advance(weights, reclamation_epoch_before, true)
                    {
                        own_unpin_retried = true;
                        continue;
                    }
                } else {
                    if wait_for_reclamation_advance(weights, reclamation_epoch_before, false) {
                        continue;
                    }
                    if !own_unpin_retried && weights.has_releasable_pinned_ple() {
                        let _ = weights.unpin_gguf_ple();
                        if wait_for_reclamation_advance(weights, reclamation_epoch_before, true) {
                            own_unpin_retried = true;
                            continue;
                        }
                    }
                }
                return if weights.unpin_safe_embed_tokens() {
                    resolve_plan(weights)
                } else {
                    Err(pin_err)
                };
            }
        }
    }
}

/// Run [`resolve_post_pin_plan`] while forbidding streamed expert-cap
/// reductions whenever a unified-memory GGUF PLE pin is held
/// (`candidate_ple_unified > 0 && weights.pinned_ple_bytes() > 0`).
///
/// If planning fails while a unified-memory PLE pin remains held (e.g. a
/// non-releasable `MLX_QWEN4_PLE_PIN=1` pin or a concurrent active-memory
/// jump between pre-settle validation and [`settle`]), unpins the PLE, waits
/// for its reservation to unregister, and retries once with
/// `forbid_cap_reduction = false`.
pub fn resolve_post_pin_plan_with_unpin_fallback<T, FResolve, FNeedsUnpin>(
    weights: &mut super::weights::Store,
    candidate_ple_unified: u64,
    mut resolve_plan: FResolve,
    plan_needs_ple_unpin: FNeedsUnpin,
) -> Result<T>
where
    FResolve: FnMut(&mut super::weights::Store, bool) -> Result<T>,
    FNeedsUnpin: Fn(&T) -> bool,
{
    match resolve_post_pin_plan(
        weights,
        |w| resolve_plan(w, candidate_ple_unified > 0 && w.pinned_ple_bytes() > 0),
        plan_needs_ple_unpin,
    ) {
        Ok(resolved) => Ok(resolved),
        Err(post_pin_err) if candidate_ple_unified > 0 && weights.pinned_ple_bytes() > 0 => {
            tracing::warn!(
                target: "mlx_core::qwen4_exp",
                pinned_mib = weights.pinned_ple_bytes() / (1 << 20),
                error = %post_pin_err.reason,
                "Post-pin memory plan failed after MLX_QWEN4_PLE_PIN=1; unpinning PLE and falling back to streamed PlePool"
            );
            let _ = weights.unpin_gguf_ple();
            weights.wait_for_pending_ple_release();
            resolve_plan(weights, false)
        }
        Err(post_pin_err) => Err(post_pin_err),
    }
}

/// The checkpoint's config: the GGUF's metadata, or `config.json` beside
/// the safetensors.
pub(super) fn checkpoint_config(weights: &super::weights::Store, path: &Path) -> Result<Config> {
    let mut c = if weights.gguf {
        super::gguf::config(weights)?
    } else {
        let raw = std::fs::read(path.join("config.json"))
            .map_err(|e| Error::from_reason(e.to_string()))?;
        let raw = serde_json::from_slice(&raw).map_err(|e| Error::from_reason(e.to_string()))?;
        Config::parse(&raw)?
    };
    c.activation_bf16 = weights.embedding_is_bf16();
    Ok(c)
}

/// Attach the auxiliary checkpoint's descriptors (MTP and vision a GGUF
/// omits) and return the raw config the vision tower is read from.
pub fn attach_auxiliary(
    weights: &mut super::weights::Store,
    config: &mut Config,
    path: &Path,
    auxiliary: Option<&str>,
) -> Result<serde_json::Value> {
    if let Some(aux) = auxiliary {
        return super::auxiliary::attach(weights, config, Path::new(aux));
    }
    if weights.gguf {
        return super::gguf::attach_mmproj(weights, config, path);
    }
    Ok(serde_json::from_slice(&std::fs::read(
        path.join("config.json"),
    )?)?)
}

/// What a load of a Flash Next checkpoint would serve, priced before it
/// loads.
#[napi(object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4ExpContextEstimate {
    /// Tokens any turn (AR, image, MTP) may hold.
    pub window_tokens: u32,
    /// `'memory'` when the plan binds the window, `'model'` when the
    /// trained window does.
    pub bound: String,
}

/// The plan a load makes, from the descriptors: the store plan, then the
/// engine plan with the fixed weights loaded and the stores at their cap.
#[cfg_attr(not(test), allow(dead_code))]
pub fn estimate(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
) -> Result<Qwen4ExpContextEstimate> {
    estimate_with_margin(
        label,
        c,
        inventory,
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        crate::engine::memory_plan::Margin::Unguarded,
    )
}

#[allow(clippy::too_many_arguments)]
fn estimate_with_margin_detailed(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    margin: crate::engine::memory_plan::Margin,
) -> Result<(Qwen4ExpContextEstimate, u32)> {
    let live = LiveMemory {
        active_bytes: live.active_bytes.saturating_add(draft.weights),
        ..live
    };
    let decision = plan_store_with_ssd_kv_policy(
        label,
        c,
        inventory,
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        margin,
    )?;
    let loaded = LiveMemory {
        active_bytes: live
            .active_bytes
            .saturating_add(inventory.store_fixed_bytes),
        ..live
    };
    let held_back = decision
        .store
        .expert_cap_bytes
        .saturating_add(decision.store.row_cache_bytes)
        .saturating_add(vision_reserve_bytes(c, inventory));
    let plan = plan_engine_with_margin(
        label,
        c,
        loaded,
        held_back,
        max_memory,
        has_mtp,
        disk,
        draft,
        decision.states,
        margin,
    )?;
    let pool = plan.pool.as_ref().ok_or_else(|| {
        Error::from_reason(format!("{label} memory plan: the load planned no pool"))
    })?;
    let ssd_kv = SsdKvPlan::resolve(
        c,
        pool,
        has_mtp,
        disk,
        max_context,
        crate::accelerator::host_has_metal(),
    );
    check_context_with_ssd_kv(label, &plan, max_context, ssd_kv)?;
    let physical_window = pool.lane.window.maximum();
    let effective_window = ssd_kv.map_or(physical_window, |s| s.virtual_window_tokens);
    let cap = max_context.unwrap_or_else(|| c.served_context_tokens());
    let bound = if effective_window < pool.lane.window.window {
        "memory"
    } else {
        "model"
    };
    Ok((
        Qwen4ExpContextEstimate {
            window_tokens: effective_window.min(cap),
            bound: bound.to_string(),
        },
        physical_window,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_with_margin(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    margin: crate::engine::memory_plan::Margin,
) -> Result<Qwen4ExpContextEstimate> {
    estimate_with_margin_detailed(
        label,
        c,
        inventory,
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        margin,
    )
    .map(|(est, _)| est)
}

/// Like [`estimate_with_margin`], but when `draft_is_auto` is true and the
/// auto-discovered draft causes the plan or `max_context` check to fail, logs
/// a warning and retries target-only (`DraftPrice::default()`). Explicit
/// `draftModelPath` (`draft_is_auto == false`) remains strictly enforced.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_with_draft_policy(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    draft_is_auto: bool,
    margin: crate::engine::memory_plan::Margin,
) -> Result<Qwen4ExpContextEstimate> {
    match estimate_with_margin(
        label,
        c,
        inventory,
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        margin,
    ) {
        Ok(estimate) => Ok(estimate),
        Err(err) if draft_is_auto && draft != DraftPrice::default() => {
            tracing::warn!(
                "{label} estimate skipping auto-discovered DFlash2 draft: {err}; retrying target-only"
            );
            estimate_with_margin(
                label,
                c,
                inventory,
                live,
                max_memory,
                max_context,
                has_mtp,
                disk,
                DraftPrice::default(),
                margin,
            )
        }
        Err(err) => Err(err),
    }
}

/// Plan the target store with optional auto-discovered draft fallback:
/// - Explicit draft (`draft_is_auto == false`): strict (`live` already contains
///   the eagerly loaded draft weights).
/// - Auto-discovered draft (`draft_is_auto == true`): preflights both store
///   floors and `max_context` via [`estimate_with_margin`] BEFORE shrinking
///   target residency or loading draft weights; if that fails, logs a warning
///   and retries target-only.
///
/// Returns `(decision, keep_draft)`.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn plan_store_with_draft_policy(
    label: &str,
    c: &Config,
    inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    has_mtp: bool,
    disk: bool,
    draft: DraftPrice,
    draft_is_auto: bool,
    margin: crate::engine::memory_plan::Margin,
) -> Result<(StoreDecision, bool)> {
    if draft_is_auto && draft != DraftPrice::default() {
        match estimate_with_margin(
            label,
            c,
            inventory,
            live,
            max_memory,
            max_context,
            has_mtp,
            disk,
            draft,
            margin,
        )
        .and_then(|_| {
            let live_with_draft = LiveMemory {
                active_bytes: live.active_bytes.saturating_add(draft.weights),
                ..live
            };
            plan_store_with_ssd_kv_policy(
                label,
                c,
                inventory,
                live_with_draft,
                max_memory,
                max_context,
                has_mtp,
                disk,
                draft,
                margin,
            )
        }) {
            Ok(decision) => return Ok((decision, true)),
            Err(err) => {
                tracing::warn!(
                    "{label} load skipping auto-discovered DFlash2 draft: {err}; retrying target-only"
                );
                let decision = plan_store_with_ssd_kv_policy(
                    label,
                    c,
                    inventory,
                    live,
                    max_memory,
                    max_context,
                    has_mtp,
                    disk,
                    DraftPrice::default(),
                    margin,
                )?;
                return Ok((decision, false));
            }
        }
    }
    let decision = plan_store_with_ssd_kv_policy(
        label,
        c,
        inventory,
        live,
        max_memory,
        max_context,
        has_mtp,
        disk,
        draft,
        margin,
    )?;
    Ok((decision, draft != DraftPrice::default()))
}

/// Sibling directory slug for Qwen3.8-Flash-Next DFlash2 companion discovery.
pub(super) const QWEN4_DFLASH2_SIBLING_SLUG: &str = "qwen3.8-flash-next-dflash2";

/// Sibling directory slug for Qwen4-35B-A3B DFlash2 companion discovery.
pub(super) const QWEN4_35B_DFLASH2_SIBLING_SLUG: &str = "qwen4-35b-a3b-dflash2";

/// Draft model loading intent resolved from [`super::Qwen4ExpLoadOptions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftRequest {
    Disabled,
    Explicit(PathBuf),
    Auto {
        auto_draft_model_path: Option<String>,
    },
}

impl DraftRequest {
    pub fn from_options(
        draft_model_path: Option<&str>,
        auto_draft_model_path: Option<String>,
        auto_load_draft: Option<bool>,
    ) -> Self {
        if let Some(raw) = draft_model_path {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("off")
            {
                return Self::Disabled;
            }
            return Self::Explicit(PathBuf::from(trimmed));
        }
        if auto_load_draft == Some(false) {
            return Self::Disabled;
        }
        Self::Auto {
            auto_draft_model_path,
        }
    }
}

fn is_qwen4_dflash2_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file() && dir.join("model.safetensors").is_file()
}

fn normalize_candidate_key(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(component.as_os_str());
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn matches_qwen38_flash_next_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let has_qwen_version = lower.contains("qwen")
        && (lower.contains("3.8")
            || lower.contains("3_8")
            || lower.contains("38")
            || lower.contains("4"));
    has_qwen_version
        && lower.contains("flash")
        && (lower.contains("next") || lower.contains("qwen4"))
}

fn matches_qwen4_35b_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let is_qwen4 = lower.contains("qwen4") || lower.contains("qwen-4") || lower.contains("qwen_4");
    is_qwen4 && lower.contains("35b") && !lower.contains("flash")
}

fn matches_qwen4_family_name(name: &str) -> bool {
    matches_qwen38_flash_next_name(name) || matches_qwen4_35b_name(name)
}

fn is_quant_subdir_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    let stripped = upper.strip_prefix("UD-").unwrap_or(&upper);
    stripped.starts_with('Q')
        || stripped.starts_with("IQ")
        || stripped.starts_with("BF16")
        || stripped.starts_with("FP16")
        || stripped.starts_with("F16")
        || stripped.starts_with("MXFP")
        || stripped.starts_with("NVFP")
}

/// Discover candidate DFlash2 draft directories for a Qwen4 / Qwen3.8-Flash-Next
/// model, mirroring `packages/lm/src/draft-companion.ts` and
/// `hy_v4_flash/dfly2/mod.rs`:
/// 1. Colocated `<modelDir>/draft/`, `<resolvedDir>/draft/`, and (for configless
///    quant subfolders like `.../qwen3.8-flash-next-gguf/UD-Q4_K_XL/*.gguf` or
///    `.../Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/*.gguf`) `<repoDir>/draft/` and
///    `<resolvedRepoDir>/draft/`.
/// 2. Host-supplied `auto_draft_model_path`.
/// 3. Case-insensitive matching sibling slug (`qwen3.8-flash-next-dflash2/` for
///    Flash-Next, `qwen4-35b-a3b-dflash2/` for Qwen4-35B-A3B, never cross-pairing)
///    across deduplicated lexical & canonical roots (without wandering above a
///    bare flat store for standalone `.gguf` files).
pub fn discover_qwen4_dflash2_candidates(
    model_path: &Path,
    auto_draft_model_path: Option<&str>,
) -> Vec<PathBuf> {
    let is_gguf = model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        || model_path.is_file();
    let dir_of = |p: &Path| -> PathBuf {
        if is_gguf {
            p.parent()
                .map_or_else(|| p.to_path_buf(), Path::to_path_buf)
        } else {
            p.to_path_buf()
        }
    };
    let model_dir = dir_of(model_path);
    let resolved = std::fs::canonicalize(model_path).ok();
    let resolved_dir = resolved.as_deref().map(dir_of);
    let model_dir_has_config = model_dir.join("config.json").is_file();
    let resolved_dir_has_config = resolved_dir
        .as_deref()
        .is_some_and(|d| d.join("config.json").is_file());
    let shard_matches = is_gguf
        && model_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(matches_qwen4_family_name);

    let quant_repo_dir_for = |dir: &Path, has_config: bool| -> Option<PathBuf> {
        if !is_gguf || has_config {
            return None;
        }
        let parent = dir.parent()?;
        if parent == dir || parent.as_os_str().is_empty() {
            return None;
        }
        let parent_matches = parent
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(matches_qwen4_family_name);
        let dir_is_quant = dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(is_quant_subdir_name);
        if parent_matches || parent.join("config.json").is_file() || (shard_matches && dir_is_quant)
        {
            Some(parent.to_path_buf())
        } else {
            None
        }
    };

    let lexical_repo_dir = quant_repo_dir_for(&model_dir, model_dir_has_config);
    let resolved_repo_dir = resolved_dir.as_deref().and_then(|rd| {
        quant_repo_dir_for(rd, resolved_dir_has_config).or_else(|| {
            (lexical_repo_dir.is_some() && !resolved_dir_has_config)
                .then(|| rd.parent().filter(|p| *p != rd).map(Path::to_path_buf))
                .flatten()
        })
    });

    let mut out = Vec::new();
    let mut seen_candidates: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut push_unique = |cand: PathBuf| {
        let key = normalize_candidate_key(&cand);
        if seen_candidates.insert(key) {
            out.push(cand);
        }
    };

    // 1. Colocated `draft/` directories.
    let mut embedded_dirs = vec![model_dir.clone()];
    if let Some(rd) = &resolved_dir {
        embedded_dirs.push(rd.clone());
    }
    if let Some(lr) = &lexical_repo_dir {
        embedded_dirs.push(lr.clone());
    }
    if let Some(rr) = &resolved_repo_dir {
        embedded_dirs.push(rr.clone());
    }
    let mut seen_embedded: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for dir in embedded_dirs {
        let key = normalize_candidate_key(&dir);
        if !seen_embedded.insert(key) {
            continue;
        }
        let cand = dir.join("draft");
        if is_qwen4_dflash2_dir(&cand) {
            push_unique(cand);
        }
    }

    // 2. Host-supplied external path (validated by caller so invalid overrides log a warning).
    if let Some(raw) = auto_draft_model_path
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let cand = PathBuf::from(raw);
        if cand.exists() || cand.symlink_metadata().is_ok() {
            push_unique(cand);
        }
    }

    // 3. Case-insensitive matching sibling slug across deduplicated roots.
    let is_model_dir_repo = !is_gguf
        || model_dir_has_config
        || model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(matches_qwen4_family_name);
    let is_resolved_dir_repo = !is_gguf
        || resolved_dir_has_config
        || resolved_dir
            .as_deref()
            .and_then(|d| d.file_name())
            .and_then(|n| n.to_str())
            .is_some_and(matches_qwen4_family_name)
        || is_model_dir_repo;

    let name_probes = [
        Some(model_path),
        Some(model_dir.as_path()),
        resolved.as_deref(),
        resolved_dir.as_deref(),
        lexical_repo_dir.as_deref(),
        resolved_repo_dir.as_deref(),
    ];
    let has_35b_name = name_probes
        .iter()
        .flatten()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
        .any(matches_qwen4_35b_name);
    let has_flash_next_name = name_probes
        .iter()
        .flatten()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
        .any(matches_qwen38_flash_next_name);
    let sibling_slugs: &[&str] = match (has_35b_name, has_flash_next_name) {
        (true, false) => &[QWEN4_35B_DFLASH2_SIBLING_SLUG],
        (false, true) => &[QWEN4_DFLASH2_SIBLING_SLUG],
        _ => &[QWEN4_DFLASH2_SIBLING_SLUG, QWEN4_35B_DFLASH2_SIBLING_SLUG],
    };

    let mut raw_roots = Vec::new();
    if is_gguf {
        raw_roots.push(model_dir.clone());
        if is_model_dir_repo
            && let Some(parent) = model_dir.parent()
            && !parent.as_os_str().is_empty()
        {
            raw_roots.push(parent.to_path_buf());
        }
        if let Some(lr) = &lexical_repo_dir {
            raw_roots.push(lr.clone());
            if let Some(parent) = lr.parent()
                && !parent.as_os_str().is_empty()
            {
                raw_roots.push(parent.to_path_buf());
            }
        }
        if let Some(rd) = &resolved_dir {
            raw_roots.push(rd.clone());
            if is_resolved_dir_repo
                && let Some(parent) = rd.parent()
                && !parent.as_os_str().is_empty()
            {
                raw_roots.push(parent.to_path_buf());
            }
        }
        if let Some(rr) = &resolved_repo_dir {
            raw_roots.push(rr.clone());
            if let Some(parent) = rr.parent()
                && !parent.as_os_str().is_empty()
            {
                raw_roots.push(parent.to_path_buf());
            }
        }
    } else {
        if let Some(parent) = model_dir.parent()
            && !parent.as_os_str().is_empty()
        {
            raw_roots.push(parent.to_path_buf());
        }
        if let Some(rd) = &resolved_dir
            && let Some(parent) = rd.parent()
            && !parent.as_os_str().is_empty()
        {
            raw_roots.push(parent.to_path_buf());
        }
    }

    let mut seen_roots: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for root in raw_roots {
        let key = normalize_candidate_key(&root);
        if !seen_roots.insert(key) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut matched: Vec<(String, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if sibling_slugs
                .iter()
                .any(|slug| name.eq_ignore_ascii_case(slug))
            {
                let p = entry.path();
                if p.is_dir() && is_qwen4_dflash2_dir(&p) {
                    matched.push((name, p));
                }
            }
        }
        matched.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, p) in matched {
            push_unique(p);
        }
    }

    out
}

/// Estimated resident bytes for the optional draft-only Q4 `a4g64` `lm_head`
/// on Metal and CUDA (`248_320 x hidden_size`, 4.5 bits/param = 9/16 bytes/param).
/// Returns `0` when disabled via `MLX_DFLASH2_DRAFT_LM_HEAD_Q4=0`, on CPU-only
/// hosts, or on non-248,320-vocab / zero-hidden geometries.
pub fn estimated_draft_q4_head_bytes(c: &Config) -> u64 {
    if !(crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available())
        || c.vocab_size != 248_320
        || c.hidden_size == 0
    {
        return 0;
    }
    let disabled = matches!(
        std::env::var("MLX_DFLASH2_DRAFT_LM_HEAD_Q4")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "FALSE" | "off" | "OFF")
    );
    if disabled {
        0
    } else {
        (c.vocab_size as u64)
            .saturating_mul(c.hidden_size as u64)
            .saturating_mul(9)
            / 16
    }
}

/// Soft residency/direct-gate admission check for an auto-discovered DFlash2
/// draft: returns `Ok(())` only when the draft keeps `store.whole == true` AND
/// does not degrade the host `direct_gate` compared to a draftless load (which
/// uses inline/auxiliary MTP when `base_has_mtp` is true; attaching DFlash2
/// disables MTP so the candidate uses `cand_inventory` with `has_mtp = false`).
#[allow(clippy::too_many_arguments)]
pub fn check_auto_draft_residency(
    label: &str,
    c: &Config,
    base_inventory: &LoadInventory,
    cand_inventory: &LoadInventory,
    live: LiveMemory,
    max_memory: Option<u64>,
    max_context: Option<u32>,
    base_has_mtp: bool,
    disk: bool,
    cand_price: DraftPrice,
    margin: crate::engine::memory_plan::Margin,
    host: Option<&super::memory::HostMemory>,
) -> std::result::Result<(), String> {
    let base_decision = plan_store_with_ssd_kv_policy(
        label,
        c,
        base_inventory,
        live,
        max_memory,
        max_context,
        base_has_mtp,
        disk,
        DraftPrice::default(),
        margin,
    )
    .ok();
    let cand_live = LiveMemory {
        active_bytes: live.active_bytes.saturating_add(cand_price.weights),
        ..live
    };
    let cand_decision = plan_store_with_ssd_kv_policy(
        label,
        c,
        cand_inventory,
        cand_live,
        max_memory,
        max_context,
        false,
        disk,
        cand_price,
        margin,
    )
    .map_err(|e| e.reason)?;
    if !cand_decision.store.whole {
        return Err(
            "auto-draft would lose whole-store expert residency (store.whole == false)".into(),
        );
    }
    if let Some(base_decision) = base_decision
        && base_decision.store.whole
        && let Some(host) = host
        && base_inventory.experts.all > 0
    {
        let base_staging = state_staging(c, base_has_mtp, disk);
        let cand_staging = state_staging(c, false, disk);
        let base_anon = base_inventory
            .store_fixed_bytes
            .saturating_add(base_decision.store.row_cache_bytes)
            .saturating_add(base_decision.allowance)
            .saturating_add(base_staging);
        let cand_anon = cand_inventory
            .store_fixed_bytes
            .saturating_add(cand_decision.store.row_cache_bytes)
            .saturating_add(cand_decision.allowance)
            .saturating_add(cand_staging)
            .saturating_add(cand_price.weights);
        let direct_budget = |anon: u64| {
            if super::memory::ignores_other_apps_host_memory() {
                host.physical
                    .saturating_sub(super::memory::DIRECT_MARGIN)
                    .saturating_sub(anon)
            } else {
                super::memory::bank_gate(host, anon, super::memory::DIRECT_MARGIN).bank_budget
            }
        };
        let base_direct_ok = direct_budget(base_anon) >= base_inventory.experts.all;
        let cand_direct_ok = direct_budget(cand_anon) >= cand_inventory.experts.all;
        if base_direct_ok && !cand_direct_ok {
            return Err("auto-draft would degrade direct expert residency gate".into());
        }
    }
    Ok(())
}

/// The load-free estimate behind `/v1/models`: the plan a load of
/// `model_path` with `options` would make, from the tensors' descriptors
/// (no payload read, no pack sweep, no asset written). `None` when the device
/// working set is unreadable.
/// Whether keeping the optional Q4 `a4g64@t64` draft `lm_head` preserves an
/// acceptable KV context window relative to `base_w`:
/// - Always allow when `q4_w >= base_w`.
/// - Always allow when `q4_w >= 262_144` (abundant KV headroom, e.g. 839K -> 810K).
/// - For large windows (`q4_w >= 131_072`), allow at most a 10% window reduction.
/// - For tighter windows (`< 131_072`), stay strict (`q4_w >= base_w`).
pub fn q4_draft_head_preserves_window(base_w: u32, q4_w: u32) -> bool {
    const ABUNDANT_WINDOW_FLOOR: u32 = 262_144;
    const LARGE_WINDOW_FLOOR: u32 = 131_072;
    q4_w >= base_w
        || q4_w >= ABUNDANT_WINDOW_FLOOR
        || (q4_w >= LARGE_WINDOW_FLOOR && u64::from(q4_w) * 100 >= u64::from(base_w) * 90)
}

pub fn estimate_context_window_with_live(
    model_path: &Path,
    options: &super::Qwen4ExpLoadOptions,
    live: LiveMemory,
) -> Result<Qwen4ExpContextEstimate> {
    const LABEL: &str = "Qwen4Exp";
    let max_memory = max_memory_option(LABEL, options.max_memory_bytes)?;
    let max_context =
        crate::nn::rope_scaling::max_context_option(LABEL, options.max_context_tokens)?;
    let mut weights = super::weights::Store::open_descriptors(model_path)?;
    let mut config = checkpoint_config(&weights, model_path)?;
    let raw = attach_auxiliary(
        &mut weights,
        &mut config,
        model_path,
        options.auxiliary_model_path.as_deref(),
    )?;
    serve_context(LABEL, &mut config, max_context)?;
    config.kv_format = resolve_kv_format(LABEL, options.kv_format.as_deref(), &config)?;
    let checkpoint_has_mtp = super::auxiliary::validate_mtp(&weights, &config)?;
    let draft_req = DraftRequest::from_options(
        options.draft_model_path.as_deref(),
        options.auto_draft_model_path.clone(),
        options.auto_load_draft,
    );
    let vision = super::media::Vision::metadata(&raw, &weights, &config)?.available();
    let base_inventory = weights.load_inventory(&config, vision)?;
    let cand_inventory = if checkpoint_has_mtp {
        weights.set_mtp_disabled(true);
        let inv = weights.load_inventory(&config, vision)?;
        weights.set_mtp_disabled(false);
        inv
    } else {
        base_inventory
    };
    let env = std::env::var(crate::cold_tier::PERSIST_PAGED_CACHE_ENV).ok();
    let disk = if super::paged_host_enabled_for_config(&config) {
        super::disk_plan(LABEL, options, env.as_deref())?.1
    } else {
        false
    };
    let margin = host_margin();
    let draft_is_auto = matches!(draft_req, DraftRequest::Auto { .. });
    let (draft, has_draft) = match draft_req {
        DraftRequest::Disabled => (DraftPrice::default(), false),
        DraftRequest::Explicit(dir) => (DraftPrice::of_checkpoint(LABEL, &config, &dir)?, true),
        DraftRequest::Auto {
            auto_draft_model_path,
        } => {
            let host = if cfg!(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "windows"
            )) {
                super::memory::host_memory().ok()
            } else {
                None
            };
            let mut picked = (DraftPrice::default(), false);
            for cand in
                discover_qwen4_dflash2_candidates(model_path, auto_draft_model_path.as_deref())
            {
                let Ok(price) = DraftPrice::of_checkpoint(LABEL, &config, &cand) else {
                    continue;
                };
                if check_auto_draft_residency(
                    LABEL,
                    &config,
                    &base_inventory,
                    &cand_inventory,
                    live,
                    max_memory,
                    max_context,
                    checkpoint_has_mtp,
                    disk,
                    price,
                    margin,
                    host.as_ref(),
                )
                .is_ok()
                {
                    picked = (price, true);
                    break;
                }
            }
            picked
        }
    };
    let is_inline_mtp = checkpoint_has_mtp
        && weights.inline_mtp_block.is_some()
        && options.auxiliary_model_path.is_none();
    let resolve_target_only_mtp = || -> Result<(bool, &LoadInventory)> {
        if !is_inline_mtp {
            return Ok((checkpoint_has_mtp, &base_inventory));
        }
        let (_, keep_mtp) = plan_store_with_inline_mtp_policy(
            LABEL,
            &config,
            &base_inventory,
            &cand_inventory,
            live,
            max_memory,
            max_context,
            checkpoint_has_mtp,
            true,
            disk,
            DraftPrice::default(),
            margin,
        )?;
        if keep_mtp {
            Ok((true, &base_inventory))
        } else {
            Ok((false, &cand_inventory))
        }
    };
    let (effective_has_mtp, effective_inventory) = if has_draft {
        (false, &cand_inventory)
    } else {
        resolve_target_only_mtp()?
    };
    let ((base_est, base_physical_w), draft, has_draft, effective_has_mtp, effective_inventory) =
        match estimate_with_margin_detailed(
            LABEL,
            &config,
            effective_inventory,
            live,
            max_memory,
            max_context,
            effective_has_mtp,
            disk,
            draft,
            margin,
        ) {
            Ok(est) => (
                est,
                draft,
                has_draft,
                effective_has_mtp,
                effective_inventory,
            ),
            Err(err) if draft_is_auto && has_draft => {
                tracing::warn!(
                    "{LABEL} estimate skipping auto-discovered DFlash2 draft: {err}; retrying target-only"
                );
                let (fallback_mtp, fallback_inv) = resolve_target_only_mtp()?;
                (
                    estimate_with_margin_detailed(
                        LABEL,
                        &config,
                        fallback_inv,
                        live,
                        max_memory,
                        max_context,
                        fallback_mtp,
                        disk,
                        DraftPrice::default(),
                        margin,
                    )?,
                    DraftPrice::default(),
                    false,
                    fallback_mtp,
                    fallback_inv,
                )
            }
            Err(err) => return Err(err),
        };
    if has_draft && draft.weights > 0 {
        let q4_bytes = estimated_draft_q4_head_bytes(&config);
        if q4_bytes > 0 {
            let with_q4 = DraftPrice {
                weights: draft.weights.saturating_add(q4_bytes),
                ..draft
            };
            if let Ok((q4_est, q4_physical_w)) = estimate_with_margin_detailed(
                LABEL,
                &config,
                effective_inventory,
                live,
                max_memory,
                max_context,
                effective_has_mtp,
                disk,
                with_q4,
                margin,
            ) && q4_draft_head_preserves_window(base_physical_w, q4_physical_w)
            {
                return Ok(q4_est);
            }
        }
    }
    Ok(base_est)
}

/// The load-free estimate behind `/v1/models`: the plan a load of
/// `model_path` with `options` would make, from the tensors' descriptors
/// (no payload read, no pack sweep, no asset written). `None` when the device
/// working set is unreadable.
#[napi]
pub async fn estimate_qwen4_exp_context_window(
    model_path: String,
    options: Option<super::Qwen4ExpLoadOptions>,
) -> Result<Option<Qwen4ExpContextEstimate>> {
    const LABEL: &str = "Qwen4Exp";
    let options = options.unwrap_or_default();
    let _ = max_memory_option(LABEL, options.max_memory_bytes)?;
    let _ = crate::nn::rope_scaling::max_context_option(LABEL, options.max_context_tokens)?;
    napi::bindgen_prelude::spawn_blocking(move || {
        let Some(live) = super::memory::live_memory() else {
            return Ok(None);
        };
        estimate_context_window_with_live(Path::new(&model_path), &options, live).map(Some)
    })
    .await
    .map_err(|error| Error::from_reason(format!("{LABEL} estimate: {error}")))?
}
