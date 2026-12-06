//! The memory plan a Flash Next load serves its lanes from: the stores are
//! planned before any payload read (Splash `planStreamedMemory`), the lanes
//! after the load from what is resident (Splash `evaluateEngineMemoryPlan`).

use std::path::{Path, PathBuf};

use napi::{Error, Result};
use napi_derive::napi;

use crate::array::DType;
use crate::engine::memory_plan::{
    KvLayout, LaneShape, LiveMemory, MemoryBound, MemoryFootprint, MemoryPlan, PoolInput,
    RESIDENT_ALLOWANCE_TOKENS, SPECULATIVE_SCRATCH_TOKENS, StorePlan, StreamedInputs, StreamedPart,
    allowance_dynamic_bytes, check_max_context, hard_budget_bytes, max_memory_option,
    plan_streamed_store, resolve_kv_format as resolve_kv_format_shared, table_share_bytes,
};
use crate::transformer::KvFormat;

use super::config::Config;
use super::memory::{
    draft_hidden_row_bytes, draft_index_bytes_per_token, draft_state_bytes, prefill_scratch,
    row_state_bytes, state_bytes,
};
use crate::models::qwen3_5::dflash2::{DFlash2Config, dflash2_file_bytes, read_dflash2_config};
use crate::models::qwen3_5::dflash2_state::store::lineage_bytes;

/// The Flash Next KV page (Splash `QwenHybridLayout::kvLayout`): K/V of the
/// attention layers in the load's format and the indexer's bf16 block keys
/// beside them.
pub(super) fn flash_next_layout(c: &Config) -> KvLayout {
    KvLayout::of(
        full_attention_layers(c),
        c.num_key_value_heads as i32,
        c.head_dim as i32,
        DType::BFloat16,
        c.kv_format,
    )
    .with_index(c.indexer_head_dim as u64)
}

/// The page format of a load: `requested` (`kvFormat`), else int8 where the
/// Metal int8 page store and dequantize serve the head (128 or 256 wide), else
/// bf16. On non-Metal backends (CUDA/CPU), always defaults to bf16 because the
/// paged int8 KV pool is Metal-only.
pub(super) fn resolve_kv_format(
    label: &str,
    requested: Option<&str>,
    c: &Config,
) -> Result<KvFormat> {
    resolve_kv_format_for_metal(label, requested, c, crate::accelerator::host_has_metal())
}

fn resolve_kv_format_for_metal(
    label: &str,
    requested: Option<&str>,
    c: &Config,
    has_metal: bool,
) -> Result<KvFormat> {
    let served = has_metal && matches!(c.head_dim, 128 | 256);
    let default = if served {
        KvFormat::Int8
    } else {
        KvFormat::Bf16
    };
    resolve_kv_format_shared(label, requested, default, served, || {
        if !has_metal {
            "int8 KV pages require Metal; load with kvFormat 'bf16'".to_string()
        } else {
            format!(
                "no int8 page kernels for head_dim {}; load with kvFormat 'bf16'",
                c.head_dim
            )
        }
    })
}

pub(super) fn full_attention_layers(c: &Config) -> usize {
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
pub(super) fn transient(c: &Config, window: u32) -> u64 {
    prefill_scratch(c, planned_chunk_for(c), window as usize)
}

/// Splash `servedFor` on `c`: YaRN past the native window, with the
/// startup line.
pub(super) fn serve_context(label: &str, c: &mut Config, max_context: Option<u32>) -> Result<()> {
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
pub(super) fn check_context(
    label: &str,
    plan: &MemoryPlan,
    max_context: Option<u32>,
) -> Result<()> {
    match plan.pool.as_ref() {
        Some(pool) => check_max_context(pool.lane.window, plan.bound, max_context)
            .map_err(|error| Error::from_reason(error.message(label))),
        None => Ok(()),
    }
}

/// The pool lane: one cell and `state` held beside the pool, priced pages
/// from the runway, the served window.
pub(super) fn pool_input<'a>(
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
/// outputs a tapped pass keeps until it ends (a drafted turn's passes are
/// one prefill window at most: it starts only on filled banks), and the
/// evaluated taps kept between cycles (the ring's rows and the last pass).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DraftPrice {
    pub weights: u64,
    pub ring: u64,
    pub pass_taps: u64,
    pub kept_taps: u64,
}

impl DraftPrice {
    pub(super) fn of(c: &Config, draft: &DFlash2Config, weights: u64) -> Self {
        let taps = draft.target_layers.len() as u64;
        let pass = planned_chunk_for(c) as u64;
        let ring_rows = draft.sliding_window.saturating_sub(1) as u64;
        Self {
            weights,
            ring: draft.kv_ring_bytes(),
            pass_taps: taps * pass * draft_hidden_row_bytes(c),
            kept_taps: taps * (ring_rows + pass) * c.hidden_size as u64 * 2,
        }
    }

    /// The draft's bytes in the one lane, whatever the window.
    pub(super) fn lane(&self) -> u64 {
        self.ring
            .saturating_add(self.pass_taps)
            .saturating_add(self.kept_taps)
    }

    /// The price of the draft in `dir` for a target of config `c`, before
    /// it loads: its checkpoint file stands for its weights.
    pub(super) fn of_checkpoint(label: &str, c: &Config, dir: &Path) -> Result<Self> {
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
        let weights = dflash2_file_bytes(dir).map_err(|error| refused(error.reason))?;
        Ok(Self::of(c, &draft, weights))
    }
}

/// The lane's state besides the cell: with MTP weights, the draft history
/// every prefill keeps for a `W`-token turn (draft K/V and indexer keys of
/// every row, a full prefill window of hidden rows waiting) and an MTP
/// turn's verify snapshots, which grows with `W`; with a DFlash2 draft,
/// its lane. The lane is one and charged once (Splash
/// `evaluateEngineMemoryPlan` `availableForOneRequestKv`).
pub(super) fn lane_state(c: &Config, has_mtp: bool, draft: DraftPrice) -> impl Fn(u32) -> u64 + '_ {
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
pub(super) fn state_staging(c: &Config, has_mtp: bool, disk: bool) -> u64 {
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
pub(super) fn row_cache_share(c: &Config, read_staging: u64) -> StreamedPart {
    row_cache_share_with_resident_token(c, read_staging, false)
}

/// [`row_cache_share`] when `token_embd.weight` is pinned as a resident
/// quantized bank (`resident_token_embd = true`), dropping the 512 MiB decoded
/// token-row LRU share.
pub(super) fn row_cache_share_with_resident_token(
    c: &Config,
    read_staging: u64,
    resident_token_embd: bool,
) -> StreamedPart {
    let ple = if c.ple_layer_ids.is_empty() {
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
pub(super) struct LoadInventory {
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
pub(super) struct StoreDecision {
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
pub(super) const STORED_STATES: u64 = 10;

/// [`STORED_STATES`] states at `tokens` rows, priced as a publication checks
/// one (`Inner::room_for_state`): the cell, its draft part with the MTP head
/// at the larger of its sizes over the prefill windows (linear in the rows
/// the window drains, so at one of its ends), and its lineage.
pub(super) fn states_reserve(c: &Config, has_mtp: bool, tokens: u32) -> u64 {
    let rows = tokens as usize;
    let state = |chunk: usize| state_bytes(c, rows as u64, chunk as u64, has_mtp);
    let one = state(planned_chunk_for(c))
        .max(state(1))
        .saturating_add(lineage_bytes(rows, rows / super::prefix_state::BLOCK_ROWS));
    STORED_STATES.saturating_mul(one)
}

/// Hard-budget margin below the reported device working set.
///
/// Metal keeps `Margin::Unguarded` (15% + 1 GiB) unchanged. Unified-memory
/// CUDA hosts (e.g. RTX Spark N1X 102.03 GiB pool carved from 118.49 GiB
/// physical RAM) already exclude the OS share from `total_device_bytes` and
/// still pass `direct_gate`'s 4 GiB live-RAM margin, so `Margin::Ledger`
/// (`max(1 GiB, 2%)`) avoids double-subtracting ~16 GiB and admits 100%
/// direct expert residency. Discrete CUDA keeps `Margin::Unguarded`.
pub(super) fn host_margin() -> crate::engine::memory_plan::Margin {
    let c = crate::accelerator::caps();
    if !crate::accelerator::host_has_metal()
        && crate::accelerator::host_has_cuda()
        && c.is_unified_memory
    {
        crate::engine::memory_plan::Margin::Ledger
    } else {
        crate::engine::memory_plan::Margin::Unguarded
    }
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
pub(super) fn plan_store(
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
pub(super) fn plan_store_with_margin(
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
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn plan_lanes(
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
pub(super) fn vision_reserve_bytes(c: &Config, inventory: &LoadInventory) -> u64 {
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
fn plan_lanes_with_margin(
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
pub(super) fn plan_engine(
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
pub(super) fn cuda_multilane_draft_reserve(c: &Config, draft: DraftPrice) -> u64 {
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
pub(super) fn cuda_windows_wddm_commit_reserve() -> u64 {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_engine_with_margin(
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
        {
            return Ok(reserved);
        }
    }
    Ok(plan)
}

/// Splash plans the stores again with their loaded sizes (`storesPlan`): an
/// engine plan that leaves the lanes less than the allowance takes the
/// shortfall back from the store's held-back cap, which `lower` gives up
/// before any of it is allocated.
pub(super) fn settle(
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
pub(super) fn attach_auxiliary(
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
pub(super) fn estimate(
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
pub(super) fn estimate_with_margin(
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
    let live = LiveMemory {
        active_bytes: live.active_bytes.saturating_add(draft.weights),
        ..live
    };
    let decision = plan_store_with_margin(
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
    check_context(label, &plan, max_context)?;
    let pool = plan.pool.as_ref().ok_or_else(|| {
        Error::from_reason(format!("{label} memory plan: the load planned no pool"))
    })?;
    let cap = max_context.unwrap_or_else(|| c.served_context_tokens());
    Ok(Qwen4ExpContextEstimate {
        window_tokens: pool.lane.window.maximum().min(cap),
        bound: pool.lane.window.bound().to_string(),
    })
}

/// Like [`estimate_with_margin`], but when `draft_is_auto` is true and the
/// auto-discovered draft causes the plan or `max_context` check to fail, logs
/// a warning and retries target-only (`DraftPrice::default()`). Explicit
/// `draftModelPath` (`draft_is_auto == false`) remains strictly enforced.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_with_draft_policy(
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
pub(super) fn plan_store_with_draft_policy(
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
            plan_store_with_margin(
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
                let decision = plan_store_with_margin(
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
    let decision = plan_store_with_margin(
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
pub(super) enum DraftRequest {
    Disabled,
    Explicit(PathBuf),
    Auto {
        auto_draft_model_path: Option<String>,
    },
}

impl DraftRequest {
    pub(super) fn from_options(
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
pub(super) fn discover_qwen4_dflash2_candidates(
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
pub(super) fn estimated_draft_q4_head_bytes(c: &Config) -> u64 {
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
pub(super) fn check_auto_draft_residency(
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
    let base_decision = plan_store_with_margin(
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
    .map_err(|e| e.reason)?;
    let cand_live = LiveMemory {
        active_bytes: live.active_bytes.saturating_add(cand_price.weights),
        ..live
    };
    let cand_decision = plan_store_with_margin(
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
    if base_decision.store.whole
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
        let base_direct_ok =
            super::memory::bank_gate(host, base_anon, super::memory::DIRECT_MARGIN).bank_budget
                >= base_inventory.experts.all;
        let cand_direct_ok =
            super::memory::bank_gate(host, cand_anon, super::memory::DIRECT_MARGIN).bank_budget
                >= cand_inventory.experts.all;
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
pub(super) fn q4_draft_head_preserves_window(base_w: u32, q4_w: u32) -> bool {
    const ABUNDANT_WINDOW_FLOOR: u32 = 262_144;
    const LARGE_WINDOW_FLOOR: u32 = 131_072;
    q4_w >= base_w
        || q4_w >= ABUNDANT_WINDOW_FLOOR
        || (q4_w >= LARGE_WINDOW_FLOOR && u64::from(q4_w) * 100 >= u64::from(base_w) * 90)
}

pub(super) fn estimate_context_window_with_live(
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
    let effective_has_mtp = checkpoint_has_mtp && !has_draft;
    let effective_inventory = if has_draft {
        &cand_inventory
    } else {
        &base_inventory
    };
    let (base_est, draft, has_draft) = match estimate_with_margin(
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
        Ok(est) => (est, draft, has_draft),
        Err(err) if draft_is_auto && has_draft => {
            tracing::warn!(
                "{LABEL} estimate skipping auto-discovered DFlash2 draft: {err}; retrying target-only"
            );
            (
                estimate_with_margin(
                    LABEL,
                    &config,
                    &base_inventory,
                    live,
                    max_memory,
                    max_context,
                    checkpoint_has_mtp,
                    disk,
                    DraftPrice::default(),
                    margin,
                )?,
                DraftPrice::default(),
                false,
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
            if let Ok(q4_est) = estimate_with_margin(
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
            ) && q4_draft_head_preserves_window(base_est.window_tokens, q4_est.window_tokens)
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

#[cfg(test)]
pub(super) mod tests;

#[cfg(test)]
mod step5c_load_plan_tests {
    use super::*;
    use crate::models::qwen4_exp::memory::flash_next_config;
    use crate::models::qwen4_exp::weights::{Store, Tensor};
    use crate::utils::gguf::GgufTensorType;

    #[test]
    fn row_cache_share_drops_token_share_when_token_embd_is_resident() {
        let c = flash_next_config();
        let staging = 6 * (64 << 20);
        let cold = row_cache_share(&c, staging);
        let resident = row_cache_share_with_resident_token(&c, staging, true);
        let token_only = table_share_bytes(1, c.vocab_size as u64, c.hidden_size as u64 * 2);
        assert!(token_only > 0);
        assert_eq!(cold.all - resident.all, token_only);
        assert_eq!(cold.minimum, resident.minimum);
    }

    #[test]
    fn load_inventory_budgets_quantized_token_embd_and_drops_token_row_share() {
        let c = flash_next_config();
        let mut store = Store::open_descriptors(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/bf16"),
        )
        .unwrap();
        store.tensors.clear();
        let base_inv = store.load_inventory(&c, false).unwrap();
        assert_eq!(base_inv.store_fixed_bytes, 0);
        assert_eq!(
            base_inv.rows,
            row_cache_share(&c, 6 * (64 << 20)),
            "without GGUF-quantized token_embd, row_cache_share keeps token share"
        );

        // Insert a GGUF-quantized IQ4_NL token_embd.weight (`248_320 x 2048` ~= 288 MiB <= 1 GiB).
        let token_desc = Tensor::gguf_descriptor(vec![248_320, 2048], GgufTensorType::IQ4NL);
        let expected_token_bytes = 248_320u64 * 2048 * 19 / 32;
        store.tensors.insert("token_embd.weight".into(), token_desc);
        let quant_inv = store.load_inventory(&c, false).unwrap();
        assert_eq!(quant_inv.store_fixed_bytes, expected_token_bytes);
        assert_eq!(
            quant_inv.rows,
            row_cache_share_with_resident_token(&c, 6 * (64 << 20), true)
        );
        // Net planned RAM (fixed + rows) drops compared to the 512 MiB BF16 token row share.
        assert!(
            quant_inv.store_fixed_bytes + quant_inv.rows.all
                < base_inv.store_fixed_bytes + base_inv.rows.all
        );

        // Unquantized F16/BF16 or >1 GiB token_embd stays out of resident budgeting.
        store.tensors.insert(
            "token_embd.weight".into(),
            Tensor::gguf_descriptor(vec![248_320, 2048], GgufTensorType::BF16),
        );
        let bf16_inv = store.load_inventory(&c, false).unwrap();
        assert_eq!(bf16_inv.store_fixed_bytes, 0);
        assert_eq!(bf16_inv.rows, base_inv.rows);
    }

    #[test]
    fn estimated_draft_q4_head_bytes_supports_qwen4_35b_hidden_size() {
        let mut c = flash_next_config();
        c.vocab_size = 248_320;
        c.hidden_size = 2048;
        let expected = if crate::accelerator::metal_ops_available()
            || crate::accelerator::cuda_ops_available()
        {
            248_320u64 * 2048 * 9 / 16
        } else {
            0
        };
        assert_eq!(estimated_draft_q4_head_bytes(&c), expected);
        c.hidden_size = 0;
        assert_eq!(estimated_draft_q4_head_bytes(&c), 0);
    }

    #[test]
    fn q4_draft_head_preserves_window_policy() {
        // Tight windows (< 131_072) stay strict: any shrinkage is rejected.
        assert!(q4_draft_head_preserves_window(65_536, 65_536));
        assert!(q4_draft_head_preserves_window(65_536, 65_537));
        assert!(!q4_draft_head_preserves_window(65_536, 65_535));
        assert!(!q4_draft_head_preserves_window(131_072, 131_071));
        assert!(!q4_draft_head_preserves_window(131_071, 130_000));

        // Abundant windows (>= 262_144) pass (e.g. 839K -> 810K).
        assert!(q4_draft_head_preserves_window(839_000, 810_000));
        assert!(q4_draft_head_preserves_window(300_000, 262_144));

        // Large windows (>= 131_072) allow <= 10% shrinkage, reject > 10%.
        assert!(q4_draft_head_preserves_window(200_000, 185_000));
        assert!(q4_draft_head_preserves_window(200_000, 180_000));
        assert!(!q4_draft_head_preserves_window(200_000, 179_999));
        assert!(!q4_draft_head_preserves_window(200_000, 170_000));
    }
}
