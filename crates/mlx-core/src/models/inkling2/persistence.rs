use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use mlx_paged_attn::CacheRecency;
use napi::bindgen_prelude::{Error, Result};

use crate::array::memory::{WeightsResident, materialize_weights, synchronize_and_clear_cache};
use crate::array::{DType, MxArray};
use crate::cache_limit;
use crate::cold_tier::{CheckpointFiles, CheckpointLoadGuard};
use crate::disk_tier::{DiskTierOptions, TierHandle};
use crate::engine::checkpoint_source::CheckpointSource;
use crate::engine::governor::governor as memory_governor;
use crate::engine::governor::governor::start_under_growth_lock;
use crate::engine::memory_plan::live_memory;
use crate::engine::persistence::{
    CheckpointLeaseGuard, GgufPreloadGuard, load_checkpoint, register_dynamic_pool,
    register_thread_memory_waker, spawn_loaded_model_thread,
};
use crate::models::quant_dispatch::{
    PerLayerMode, PerLayerQuant, QslBuildSpec, QslFp8Policy, QslSym8Policy, build_qsl,
    effective_plq_for, ensure_dense_weight_floating, ensure_row_major_kquant_layout,
    is_kquant_mode, kquant_mode_params_for_scales, load_embedding_affine_or_bf16,
    load_linear_proj_quantized_or_bf16, load_quant_settings_from_disk,
};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_MODE, LinearProj, MXFP4_BITS, MXFP4_GROUP_SIZE, MXFP4_MODE, MXFP8_BITS,
    MXFP8_GROUP_SIZE, MXFP8_MODE, NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE, QuantizedLinear,
    QuantizedSwitchLinear, normalize_scalar_outer_scale, resolve_nvfp4_outer_scale_2d,
    resolve_nvfp4_outer_scale_3d, resolve_optional_outer_scale_3d, row_major_kquant_arrays,
    try_build_fp8_e4m3_quantized_linear,
};
use crate::moe::{SwitchLinear, SwitchProj};
use crate::nn::{Embedding, LayerNorm, Linear};
use crate::stream::WiredResidency;
use crate::tokenizer::Qwen3Tokenizer;
use crate::transformer::Activations;
use crate::utils::gguf::NativeGgufFamily;
use crate::utils::gguf_import::PreloadInput;

use super::attention::Inkling2Attention;
use super::attn_res::{LoopController, LoopLayerControllers};
use super::config::{Inkling2Config, Inkling2VisionConfig};
use super::dflash2::{discover_inkling2_dflash2_candidates, is_dflash2_dir};
use super::dspark::{Inkling2DsparkModel, resolve_inkling2_dspark_candidates};
use super::kv_cache::{Inkling2KVCacheCoordinator, Inkling2PagedConfig};
use super::memory::{
    Inkling2ContextLimits, Inkling2PoolPlan, evaluate_inkling2_plan, inkling2_scheduler_lanes,
    resolve_activations, resolve_decode_share, resolve_effective_kv_format, resolve_kv_format,
    resolve_max_context, resolve_max_memory,
};
use super::model::{
    AttnInputNorm, Inkling2Inner, Inkling2LoadOptions, Inkling2Model, Inkling2PhysicalLayer,
    default_decode_share, next_inkling2_model_id,
};
use super::moe::{ExpertGateUp, Inkling2MoE};
use super::paged_forward::Inkling2PagedRuntime;
use super::scheduled_dspark::Inkling2ScheduledDsparkStates;
use super::scheduler::Inkling2SchedulerState;
use super::state_disk::compute_persistent_identity;
use super::vision::{Inkling2VisionBlock, Inkling2VisionEncoder, VisionLinear};
use crate::models::qwen3_5::dflash2::{DFlash2TargetShape, load_dflash2, read_dflash2_config};

pub const FAMILY_NAME: &str = "inkling2";

/// Minimal warmup prefill slice rows for non-Metal (CUDA) loads: exercises
/// multi-block prefill (`2 * block_size = 64`), `rows < 4` scalar prefill,
/// `9..32` MoE bucket, batched decode widths, solo `SampledVerifyTree`, and
/// multi-lane `IS_VARLEN=true` speculative verify without running all 56 Metal
/// shader-bucket row classes.
const INKLING2_CUDA_WARMUP_SLICE_ROWS: u32 = 64;

#[inline]
fn parse_skip_warmup_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|raw| {
        matches!(
            raw.trim(),
            "1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON"
        )
    })
}

#[inline]
fn skip_warmup_env_set() -> bool {
    parse_skip_warmup_env(std::env::var("MLX_SKIP_WARMUP").ok().as_deref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadWarmupMode {
    /// Skip both CUDA long-context precompile and scheduler warmup,
    /// constructing `Inkling2SchedulerState::new(inner)` directly.
    Skip,
    /// Run Metal serving scheduler warmup (`warmup::serving_scheduler`).
    Metal,
    /// Run targeted non-Metal / CUDA warmup (`warmup::run_plan`), optionally
    /// preceded by `mlx_inkling2_cuda_precompile_long_ctx`.
    CudaPlan { precompile_long_ctx: bool },
}

#[inline]
fn select_load_warmup_mode(
    host_has_metal: bool,
    scheduler_cache_available: bool,
    cuda_ops_available: bool,
    is_test: bool,
    skip_warmup_env: bool,
) -> LoadWarmupMode {
    if skip_warmup_env || !scheduler_cache_available {
        return LoadWarmupMode::Skip;
    }
    if host_has_metal {
        return LoadWarmupMode::Metal;
    }
    LoadWarmupMode::CudaPlan {
        precompile_long_ctx: !is_test && cuda_ops_available,
    }
}

/// Build the targeted CUDA load-warmup plan for Inkling-2-Mini so all hot CUDA
/// NVRTC/cublasLt kernels compile at load instead of stalling live turns:
/// - `MaxPrefill` (`64` rows -> `M >= 33` MoE + TC prefill) + `RestoreCopy` + `Widen(2..=lanes)`,
/// - `Class(2)` (`rows < 4` scalar `ink2_paged_prefill_split_cuda`),
/// - `Class(16)` (`9..32` MoE bucket + TC prefill),
/// - `Speculative { width: 1, drafts: draft_block_size }` (solo `SampledVerifyTree`),
/// - `Speculative { width: 1, drafts: 4 }` + `Speculative { width: 2, drafts: 4 }` when
///   `lanes >= 2` (linear `propose_block` + batched DFlash2 + `IS_VARLEN=true` TC attention).
pub(crate) fn inkling2_cuda_warmup_plan_for(
    lanes: u32,
    slice_rows: u32,
    speculative: bool,
    draft_block_size: Option<u32>,
) -> crate::engine::warmup::WarmupPlan {
    use crate::engine::warmup::{Step, WarmupPlan};

    let lanes = lanes.max(1);
    let mut steps = vec![Step::MaxPrefill, Step::RestoreCopy];
    steps.extend((2..=lanes).map(Step::Widen));
    for rows in [2u32, 16u32] {
        if rows <= slice_rows {
            steps.push(Step::Class(rows));
        }
    }
    if speculative {
        let solo_tree_drafts = draft_block_size.unwrap_or(7).max(1);
        steps.push(Step::Speculative {
            width: 1,
            drafts: solo_tree_drafts,
        });
        if lanes >= 2 {
            steps.push(Step::Speculative {
                width: 1,
                drafts: 4,
            });
            steps.push(Step::Speculative {
                width: 2,
                drafts: 4,
            });
        } else if solo_tree_drafts != 4 {
            steps.push(Step::Speculative {
                width: 1,
                drafts: 4,
            });
        }
    }
    WarmupPlan {
        lanes,
        slice_rows,
        steps,
    }
}

/// Compute the host-RAM anchor cap for [`super::state_disk::Inkling2StateStore`]
/// from planned concurrent decode lanes, dynamic engine headroom
/// (`memory_plan.dynamic_budget_bytes`), and single-anchor blob size.
///
/// - Low-headroom hosts stay at the legacy `(lanes * 4).clamp(8, 32)` floor.
/// - Generous-headroom hosts (e.g. 64–256 GB unified memory) scale up to ~10% of
///   `dynamic_budget_bytes` (capped at `128` anchors) so multi-round concurrent
///   parent + subagent turns stay hot in RAM without evicting parent sessions,
///   while the Governor still reclaims anchors on demand whenever KV or host
///   memory tightens.
pub fn planned_ram_state_cap(lanes: u32, dynamic_budget_bytes: u64, state_bytes: u64) -> usize {
    let lane_floor = (lanes.max(1) as usize).saturating_mul(4).clamp(8, 32);
    if state_bytes == 0 {
        return lane_floor;
    }
    let budget_cap = ((dynamic_budget_bytes / 10) / state_bytes).min(usize::MAX as u64) as usize;
    budget_cap.clamp(lane_floor, 128)
}

/// Load an Inkling2 / Inkling-2-Mini inner model from a directory or GGUF file path
/// (including optional companion `mmproj-BF16.gguf` vision encoder and embedded tokenizer).
///
/// Automatically initializes the block-paged KV runtime on Metal using **INT8 32-token KTM**
/// by default; use [`load_from_dir_with_paged_config`] or [`Inkling2Inner::enable_paged`] to
/// select `KvFormat::Bf16` or custom pool sizing.
pub async fn load_from_dir(model_path: &str) -> Result<Inkling2Inner> {
    load_from_dir_with_paged_config(model_path, None).await
}

#[inline]
pub fn inkling2_paged_backend_enabled_with(
    paged_backend: bool,
    metal_backend: bool,
    force_flat_cuda_env: Option<&str>,
) -> bool {
    if !paged_backend {
        return false;
    }
    if !metal_backend
        && force_flat_cuda_env.is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
    {
        return false;
    }
    true
}

/// Whether Inkling-2-Mini should activate the block-paged KV runtime (Metal or CUDA).
///
/// Always enabled on Metal (`compiled_forward_backend_available()`); enabled on CUDA unless
/// `MLX_INKLING2_FORCE_FLAT_CUDA=1|true|on|yes` forces the legacy flat `cuda_fast` path for A/B
/// parity testing and benchmarking.
#[inline]
pub fn inkling2_paged_backend_enabled() -> bool {
    let force_flat = std::env::var("MLX_INKLING2_FORCE_FLAT_CUDA").ok();
    inkling2_paged_backend_enabled_with(
        crate::engine::persistence::paged_kv_backend_available(),
        crate::engine::persistence::compiled_forward_backend_available(),
        force_flat.as_deref(),
    )
}

/// Load an Inkling2 / Inkling-2-Mini inner model with an explicit [`Inkling2PagedConfig`] override.
pub async fn load_from_dir_with_paged_config(
    model_path: &str,
    paged_cfg: Option<Inkling2PagedConfig>,
) -> Result<Inkling2Inner> {
    let path = Path::new(model_path);
    let lease = CheckpointLeaseGuard::resolve(path, NativeGgufFamily::Inkling2).await?;
    let source_dir = if path.is_file() {
        path.parent()
            .unwrap_or_else(|| lease.source().asset_dir())
            .to_path_buf()
    } else {
        path.to_path_buf()
    };
    let loaded = load_with_source_dir(lease.source(), &source_dir, paged_cfg).await?;
    lease.commit();
    Ok(loaded)
}

/// Load using an already-resolved [`CheckpointSource`] and model directory.
async fn load_with_source_dir(
    source: &CheckpointSource,
    source_dir: &Path,
    paged_cfg: Option<Inkling2PagedConfig>,
) -> Result<Inkling2Inner> {
    let asset_dir = source.asset_dir().to_path_buf();
    let (preload_input, gguf_vision_meta, is_gguf) = match source {
        CheckpointSource::Dir(_) => (None, None, false),
        CheckpointSource::Gguf(checkpoint) => {
            checkpoint.check_asset_config()?;
            let companion_meta = checkpoint
                .companion
                .as_ref()
                .map(|(_, gguf, _)| gguf.metadata.clone());
            (Some(checkpoint.preload_input(true)), companion_meta, true)
        }
    };

    // Run synchronously on the calling thread so MLX GPU stream affinity matches
    // subsequent forward/decode calls on the returned `Inkling2Inner`.
    load_sync(
        &asset_dir,
        source_dir,
        preload_input,
        gguf_vision_meta.as_ref(),
        is_gguf,
        paged_cfg,
    )
}

/// NAPI entry point backing [`Inkling2Model::load`]: loads weights, evaluates the unified
/// [`crate::engine::memory_plan::MemoryPlan`], registers extent-grown Group 0 + Group 1 KV pools
/// with the unified [`Governor`] ledger, activates [`WiredResidency`] + `PoolResidency`, opens
/// and adopts persistent StateDisk entries, and spawns the continuous-batching
/// [`Inkling2SchedulerState`] on a dedicated OS thread via [`ModelThread::spawn_with_scheduler`].
pub async fn load_model_with_options(
    model_path: &str,
    options: Inkling2LoadOptions,
    progress: Arc<crate::engine::load_progress::LoadProgressCell>,
) -> Result<Inkling2Model> {
    let explicit_draft_path = options.draft_model_path.clone();
    let auto_draft_path = options.auto_draft_model_path.clone();
    let auto_load_draft = options.auto_load_draft.unwrap_or(true);
    let disk_options = options.disk_tier("Inkling2")?;
    let requested_kv_format = options.kv_format.clone();
    let _ = resolve_kv_format("Inkling2", requested_kv_format.as_deref())?;
    let activations = resolve_activations("Inkling2", options.activations.as_deref())?;
    let max_memory_bytes = resolve_max_memory("Inkling2", options.max_memory_bytes)?;
    let decode_share = resolve_decode_share("Inkling2", options.decode_share)?;
    let max_context_raw = options.max_context_tokens;

    let path = Path::new(model_path);
    let lease = CheckpointLeaseGuard::resolve(path, NativeGgufFamily::Inkling2).await?;
    let source = lease.source();
    let asset_dir = source.asset_dir().to_path_buf();
    let asset_dir_str = asset_dir.display().to_string();
    let source_dir = if path.is_file() {
        path.parent().unwrap_or(&asset_dir).to_path_buf()
    } else {
        path.to_path_buf()
    };
    let (preload_input, gguf_vision_meta, is_gguf) = match source {
        CheckpointSource::Dir(_) => (None, None, false),
        CheckpointSource::Gguf(checkpoint) => {
            checkpoint.check_asset_config()?;
            let companion_meta = checkpoint
                .companion
                .as_ref()
                .map(|(_, gguf, _)| gguf.metadata.clone());
            (Some(checkpoint.preload_input(true)), companion_meta, true)
        }
    };

    struct InitMeta {
        model_id: u64,
        config: Inkling2Config,
        vision_config: Option<Inkling2VisionConfig>,
        tokenizer: Option<Arc<Qwen3Tokenizer>>,
        paged_active: bool,
        scheduled_lanes: u32,
        vision_active: bool,
        dspark_active: bool,
        context_limits: Inkling2ContextLimits,
        state_tier: TierHandle,
        warmup: Option<crate::engine::warmup::WarmupReport>,
        weight_guard: cache_limit::CacheLimitGuard,
        pool_guards: Vec<cache_limit::PoolCacheLimitGuard>,
    }

    let max_lanes = inkling2_scheduler_lanes();
    let (thread, meta) = spawn_loaded_model_thread(
        "Inkling2 model thread terminated during initialization",
        move || -> Result<(Inkling2SchedulerState, InitMeta)> {
            let gguf_identity = preload_input.as_ref().map(|input| input.identity());
            let ckpt_files = CheckpointFiles::new(&asset_dir, gguf_identity.as_ref());
            let mut load_guard =
                CheckpointLoadGuard::before_read(ckpt_files, disk_options.reads_identity());

            // 1. Load & materialize target backbone weights first so an OOM while
            //    materializing an auto-discovered draft cannot abort startup.
            let mut inner = load_weights_sync(
                &asset_dir,
                preload_input,
                gguf_vision_meta.as_ref(),
                is_gguf,
            )?;
            let paged_enabled = inkling2_paged_backend_enabled();
            let cuda_fast = !paged_enabled && inner.use_cuda_fast();
            let (kv_format, cuda_kv_format) = resolve_effective_kv_format(
                "Inkling2",
                requested_kv_format.as_deref(),
                paged_enabled,
                cuda_fast,
            )?;
            inner.cuda_kv_format = cuda_kv_format;
            // Drop cloned host-backed `weight_arrays` handles BEFORE promoting weights to CUDA
            // device memory (and before step 2 so `inner.lm_head` is already device-resident for
            // DSpark Markov folding).
            let mut resident = materialize_and_promote_weights(&mut inner)?;
            synchronize_and_clear_cache();

            // 2. Load & materialize optional DFlash2 / DSpark drafter weights.
            // When the memory-planned paged runtime is active, defer prebuilding the
            // optional ~247 MiB Q4 draft `lm_head` until right after a baseline
            // `evaluate_inkling2_plan` probe so the optional Q4 head can never silently
            // reduce usable context length or concurrent decode lanes.
            let (draft_kind, initial_draft_resident) = load_inkling2_draft_into(
                &mut inner,
                &source_dir,
                &asset_dir,
                is_gguf,
                explicit_draft_path.as_deref(),
                auto_draft_path.as_deref(),
                auto_load_draft,
                !paged_enabled,
            )?;
            load_guard.record_read();

            let trained_window = u32::try_from(inner.config.max_position_embeddings)
                .unwrap_or(u32::MAX)
                .max(1);
            let max_context = resolve_max_context("Inkling2", max_context_raw, trained_window)?;
            inner.decode_share = decode_share;
            inner.max_context = max_context;
            inner.activations = activations;
            inner.disk_options = disk_options.clone();

            let mut pool_guards: Vec<cache_limit::PoolCacheLimitGuard> = Vec::new();
            let mut state_tier = TierHandle::default();
            let mut scheduled_lanes = 1u32;
            let mut context_limits = Inkling2ContextLimits::from_parts(
                trained_window,
                max_context.unwrap_or(trained_window),
                0,
                super::kv_cache::INKLING2_PAGED_BLOCK_SIZE,
                false,
                kv_format,
                false,
                None,
            );

            // 3. Plan & allocate extent-grown Group 0 + Group 1 KV pools under Governor Ledger.
            // If an auto-discovered draft does not fit the KV/memory budget, step down cleanly
            // (`AutoDflash2 -> AutoDspark -> pure AR`) while keeping explicit drafts strict.
            if paged_enabled {
                // Probe baseline serving capacity (context window + concurrent decode lanes)
                // with DFlash2 + target `lm_head` BEFORE allocating the optional ~247 MiB Q4
                // draft `lm_head`. If the baseline probe succeeds, prebuild the optional Q4
                // head now so its bytes are present in `live_memory()` for KV budgeting; if it
                // shrinks capacity or fails to fit, `plan_kv_with_auto_draft_fallback` evicts
                // and disables the Q4 head before allocating KV pools.
                let mut q4_baseline_capacity: Option<PlannedCapacity> = None;
                if inner.dflash2.is_some() {
                    let baseline_live = {
                        let _growth = crate::cache_limit::pool_growth_lock()
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        live_memory()
                    };
                    let baseline_probe = baseline_live.and_then(|live| {
                        evaluate_inkling2_plan(
                            "Inkling2",
                            &inner.config,
                            kv_format,
                            live,
                            max_memory_bytes,
                            max_context,
                            max_lanes,
                            disk_options.cache_disk,
                            inner.dflash2.as_ref().map(|d| &d.config),
                        )
                        .ok()
                        .map(|plan| PlannedCapacity::from_pool_plan(&plan))
                    });
                    if let Some(baseline) = baseline_probe {
                        let draft_head_bytes = inner
                            .dflash2
                            .as_mut()
                            .map_or(0, |draft| draft.prebuild_draft_af4g64_head(&inner.lm_head));
                        synchronize_and_clear_cache();
                        if draft_head_bytes > 0 {
                            q4_baseline_capacity = Some(baseline);
                            tracing::info!(
                                "Inkling2 DFlash2 prebuilt optional Q4 draft lm_head ({:.1} MiB; baseline capacity: {} tokens, {} lanes)",
                                draft_head_bytes as f64 / (1024.0 * 1024.0),
                                baseline.effective_window_tokens,
                                baseline.lanes,
                            );
                        }
                    } else if let Some(draft) = inner.dflash2.as_mut() {
                        // Baseline DFlash2 with target lm_head already did not fit (or
                        // live_memory was unavailable); permanently disable the optional Q4
                        // draft lm_head so it can never lazily allocate unbudgeted memory
                        // later if a subsequent planning attempt succeeds.
                        draft.disable_draft_af4g64_head();
                    }
                }

                struct KvPlanFallbackCtx<'a> {
                    inner: &'a mut Inkling2Inner,
                    extra_resident: Option<WeightsResident>,
                    q4_baseline_capacity: Option<PlannedCapacity>,
                }

                let model_id = inner.model_id;
                let mut plan_ctx = KvPlanFallbackCtx {
                    inner: &mut inner,
                    extra_resident: initial_draft_resident,
                    q4_baseline_capacity,
                };
                let ((pool_plan, guard, mut coordinator), _final_draft_kind) =
                    plan_kv_with_auto_draft_fallback(
                        &mut plan_ctx,
                        draft_kind,
                        |ctx, _kind| {
                            let recency = Arc::clone(&ctx.inner.cache_recency);
                            let cfg_ref = &ctx.inner.config;
                            let dflash2_cfg = ctx.inner.dflash2.as_ref().map(|d| &d.config);
                            let q4_head_resident = ctx
                                .inner
                                .dflash2
                                .as_ref()
                                .is_some_and(|d| d.has_prebuilt_draft_af4g64_head());
                            let q4_baseline = ctx.q4_baseline_capacity;
                            start_under_growth_lock(memory_governor(), || {
                                let live = live_memory().ok_or_else(|| {
                                    Error::from_reason(
                                        "Inkling2 memory plan: GPU working set unavailable",
                                    )
                                })?;
                                let plan = evaluate_inkling2_plan(
                                    "Inkling2",
                                    cfg_ref,
                                    kv_format,
                                    live,
                                    max_memory_bytes,
                                    max_context,
                                    max_lanes,
                                    disk_options.cache_disk,
                                    dflash2_cfg,
                                )?;
                                if let Some((planned, baseline)) = reduced_capacity_for_q4_head(
                                    &plan,
                                    q4_baseline,
                                    q4_head_resident,
                                ) {
                                    return Ok(KvPlanAttempt::ReducedCapacity { planned, baseline });
                                }
                                let (reg_guard, coord) =
                                    Inkling2KVCacheCoordinator::new_with_memory_plan(
                                        cfg_ref,
                                        &plan,
                                        model_id,
                                        memory_governor(),
                                        Arc::clone(&recency),
                                        activations,
                                    )?;
                                Ok(KvPlanAttempt::Ready((plan, reg_guard, coord)))
                            })
                        },
                        |ctx| {
                            let Some(draft) = ctx.inner.dflash2.as_mut() else {
                                return false;
                            };
                            if !draft.has_prebuilt_draft_af4g64_head() {
                                return false;
                            }
                            let freed = draft.disable_draft_af4g64_head();
                            synchronize_and_clear_cache();
                            tracing::info!(
                                "Evicted and disabled optional DFlash2 Q4 draft lm_head ({:.1} MiB reclaimed)",
                                freed as f64 / (1024.0 * 1024.0),
                            );
                            true
                        },
                        |ctx| {
                            ctx.inner.dflash2 = None;
                            ctx.inner.dflash2_identity = None;
                            synchronize_and_clear_cache();
                        },
                        |ctx| {
                            let (loaded, dspark_resident) =
                                load_auto_dspark_into(ctx.inner, &source_dir, &asset_dir, is_gguf);
                            ctx.extra_resident = dspark_resident;
                            loaded
                        },
                        |ctx| {
                            ctx.inner.dspark = None;
                            ctx.extra_resident = None;
                            synchronize_and_clear_cache();
                        },
                    )?;
                let KvPlanFallbackCtx { extra_resident, .. } = plan_ctx;
                if let Some(extra) = extra_resident {
                    resident = resident.and(extra);
                }

                // Register every group's pool with cache_limit::coordinator() + growth notifier.
                for gid in 0..coordinator.groups().len() {
                    let initial_bytes = coordinator
                        .adapter(gid)
                        .map(|a| a.pool_resident_bytes())
                        .unwrap_or(0);
                    let pool_guard = if let Ok(adapter) = coordinator.adapter_mut(gid) {
                        register_dynamic_pool(adapter, initial_bytes)
                    } else {
                        cache_limit::coordinator().register_pool(initial_bytes)
                    };
                    pool_guards.push(pool_guard);
                }

                let int8_queries =
                    super::paged_forward::resolved_int8_query_from(kv_format, activations)
                        .is_some();
                scheduled_lanes = pool_plan.lanes;
                context_limits = Inkling2ContextLimits::from_parts(
                    trained_window,
                    pool_plan.effective_window_tokens,
                    pool_plan.global_max_blocks,
                    pool_plan.block_size,
                    true,
                    pool_plan.kv_format,
                    int8_queries,
                    Some(model_id),
                );
                let max_chunk = pool_plan.max_chunk;
                let dynamic_budget_bytes = pool_plan.memory_plan.dynamic_budget_bytes;
                let state_bytes = super::memory::state_blob_bytes_with_draft(
                    &inner.config,
                    pool_plan.kv_format,
                    pool_plan.block_size,
                    inner.dflash2.as_ref().map(|d| &d.config),
                )
                .unwrap_or(0);
                let ram_cap =
                    planned_ram_state_cap(pool_plan.lanes, dynamic_budget_bytes, state_bytes);
                inner.memory_plan = Some(pool_plan.memory_plan);
                inner.memory_registration = Some(guard);
                inner.wired = Some(WiredResidency::new(WiredResidency::working_set_minus_pools));
                inner.paged = Some(Inkling2PagedRuntime::from_coordinator(
                    coordinator,
                    max_chunk,
                    Arc::clone(&inner.cache_recency),
                ));

                // 3. Configure StateStore geometry + RAM cap, attach StateDisk SSD tier & adopt
                //    persistent entries on restart.
                let dflash2_cfg = inner.dflash2.as_ref().map(|d| &d.config);
                let geom_opt = inner.paged.as_mut().and_then(|rt| {
                    rt.state_store.attach_host_budget();
                    rt.state_store.set_ram_cap(ram_cap);
                    let geom =
                        super::state_disk::Inkling2StateGeometry::from_coordinator_with_draft(
                            &inner.config,
                            &rt.coordinator,
                            dflash2_cfg,
                        )
                        .ok()?;
                    rt.state_store.set_geometry(geom.clone());
                    Some(geom)
                });
                if let Some(geom) = geom_opt {
                    let draft_id_ready =
                        inner.dflash2.is_none() || inner.dflash2_identity.is_some();
                    let persistent_id = if disk_options.reads_identity() && draft_id_ready {
                        inner.paged.as_ref().and_then(|rt_ref| {
                            compute_persistent_identity(
                                &inner.config,
                                &rt_ref.coordinator,
                                &geom,
                                activations,
                                ckpt_files,
                                &resident,
                                &load_guard,
                                inner.dflash2_identity.as_deref(),
                            )
                        })
                    } else {
                        None
                    };
                    if let Some(handle) =
                        inner.attach_state_disk(&disk_options, move || persistent_id)
                    {
                        state_tier = handle;
                    }
                }
            }

            let weight_bytes = inner.weight_bytes();
            let weight_guard = cache_limit::coordinator().register(weight_bytes);
            let mut meta = InitMeta {
                model_id: inner.model_id,
                config: inner.config.clone(),
                vision_config: inner.vision_encoder.as_ref().map(|v| v.config.clone()),
                tokenizer: inner.tokenizer.clone(),
                paged_active: inner.paged.is_some(),
                scheduled_lanes,
                vision_active: inner.vision_encoder.is_some(),
                dspark_active: inner.has_mtp_weights(),
                context_limits,
                state_tier,
                warmup: None,
                weight_guard,
                pool_guards,
            };
            let warmup_mode = select_load_warmup_mode(
                crate::accelerator::host_has_metal(),
                crate::engine::hybrid_scheduler::HybridSchedulerBackend::scheduler_cache_available(
                    &inner,
                ),
                crate::accelerator::cuda_ops_available(),
                cfg!(test),
                skip_warmup_env_set(),
            );
            let (scheduler_state, warmup) = match warmup_mode {
                LoadWarmupMode::Skip => (Inkling2SchedulerState::new(inner)?, None),
                LoadWarmupMode::Metal => {
                    crate::engine::warmup::serving_scheduler(inner, &progress, true)?
                }
                LoadWarmupMode::CudaPlan {
                    precompile_long_ctx,
                } => {
                    use crate::engine::hybrid_scheduler::HybridSchedulerBackend;
                    if precompile_long_ctx {
                        let use_int8_kv = inner.paged.as_ref().is_some_and(|rt| {
                            rt.coordinator.kv_dtype() == super::kernels::Inkling2KvDtype::Int8
                        });
                        let precompile_t0 = std::time::Instant::now();
                        // SAFETY: FFI precompiles long-context CUDA attention NVRTC kernels
                        // (no-op on non-CUDA builds).
                        unsafe {
                            mlx_sys::mlx_inkling2_cuda_precompile_long_ctx(use_int8_kv);
                        }
                        tracing::info!(
                            target: "mlx_core::inference",
                            use_int8_kv,
                            ms = precompile_t0.elapsed().as_secs_f64() * 1000.0,
                            "inkling2 cuda long-context attention precompile"
                        );
                    }
                    let lanes = crate::engine::warmup::WarmupPlan::lanes(
                        inner.scheduler_capacity(),
                        Inkling2SchedulerState::force_serial(),
                    );
                    let draft_block_size =
                        inner.dflash2.as_ref().map(|d| d.config.block_size as u32);
                    let plan = inkling2_cuda_warmup_plan_for(
                        lanes,
                        INKLING2_CUDA_WARMUP_SLICE_ROWS,
                        inner.supports_scheduled_speculation(),
                        draft_block_size,
                    );
                    let warmed = crate::engine::warmup::run_plan(inner, &progress, plan)?;
                    let report = &warmed.report;
                    tracing::info!(
                        target: "mlx_core::inference",
                        steps = report.steps,
                        skipped = report.skipped,
                        reset = report.reset,
                        turns = warmed.trace.seq_ids.len(),
                        pipelines = report.pipelines,
                        compile_ms = report.compile_ms,
                        ms = report.ms,
                        "load warm-up"
                    );
                    (
                        Inkling2SchedulerState::resume(warmed.inner, warmed.next_seq_id)?,
                        Some(warmed.report),
                    )
                }
            };
            meta.warmup = warmup;
            Ok((scheduler_state, meta))
        },
        |state, receiver| state.drive(receiver),
    )
    .await?;

    register_thread_memory_waker(meta.model_id, &thread);
    lease.commit();

    Ok(Inkling2Model {
        thread,
        config: meta.config,
        vision_config: meta.vision_config,
        tokenizer: meta.tokenizer,
        paged_active: meta.paged_active,
        scheduled_lanes: meta.scheduled_lanes,
        vision_active: meta.vision_active,
        dspark_active: meta.dspark_active,
        context_limits: meta.context_limits,
        model_assets_path: asset_dir_str,
        state_tier: meta.state_tier,
        warmup: meta.warmup,
        cache_limit_guards: Mutex::new(Some((meta.weight_guard, meta.pool_guards))),
    })
}

/// Normalize a candidate path for deduplication: prefer `fs::canonicalize` when
/// the path resolves on disk, falling back to lexically normalized components.
pub fn normalize_candidate_key(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.components().collect())
}

/// Build the ordered, deduplicated auto-discovery DFlash2 candidate list:
/// 1. Colocated `<modelDir>/draft/` (highest precedence)
/// 2. Caller-supplied auto-discovered external companion (`auto_draft_path`), if present on disk
/// 3. Sibling `<parent(modelDir)>/inkling-2-mini-dflash2/` (and other shape-matching siblings)
pub fn build_auto_dflash2_candidates(
    source_dir: &Path,
    asset_dir: &Path,
    target_shape: DFlash2TargetShape,
    auto_draft_path: Option<&str>,
) -> Vec<PathBuf> {
    let discovered = discover_inkling2_dflash2_candidates(source_dir, asset_dir, target_shape);
    let mut colocated_keys = HashSet::new();
    for dir in [source_dir, asset_dir] {
        colocated_keys.insert(normalize_candidate_key(&dir.join("draft")));
        if let Ok(canon_dir) = fs::canonicalize(dir) {
            colocated_keys.insert(normalize_candidate_key(&canon_dir.join("draft")));
        }
    }

    let mut colocated = Vec::new();
    let mut siblings = Vec::new();
    for cand in discovered {
        if colocated_keys.contains(&normalize_candidate_key(&cand)) {
            colocated.push(cand);
        } else {
            siblings.push(cand);
        }
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut push_unique = |cand: PathBuf| {
        if seen.insert(normalize_candidate_key(&cand)) {
            out.push(cand);
        }
    };

    // 1. Colocated `<modelDir>/draft/`.
    for cand in colocated {
        push_unique(cand);
    }

    // 2. Auto-discovered external companion (`auto_draft_model_path`).
    if let Some(raw) = auto_draft_path {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let cand: PathBuf = Path::new(trimmed).components().collect();
            if cand.exists() || cand.symlink_metadata().is_ok() {
                push_unique(cand);
            }
        }
    }

    // 3. Sibling `<parent(modelDir)>/inkling-2-mini-dflash2/` and other compatible siblings.
    for cand in siblings {
        push_unique(cand);
    }

    out
}

/// Provenance of the speculative draft currently attached to an [`Inkling2Inner`].
///
/// Distinguishes user-requested explicit drafts (which remain strict on KV/memory budget
/// failures) from auto-discovered drafts (which step down `AutoDflash2 -> AutoDspark -> None`
/// when startup KV planning or memory reservation fails).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadedDraftKind {
    None,
    Explicit,
    AutoDflash2,
    AutoDspark,
}

/// Returns `true` when an error from KV memory planning, governor admission, or Metal KV pool
/// allocation indicates a memory-budget / context-fit / allocation-pressure failure that releasing
/// an auto-discovered speculative draft can resolve.
///
/// Structural/configuration errors (e.g. zero global attention visits, unreadable Metal working
/// set, invalid block geometry, or out-of-scope governor logic bugs) return `false` so they
/// propagate immediately without dropping drafts or retrying.
pub fn is_memory_or_fit_error(err: &Error) -> bool {
    let msg = err.reason.as_str();
    if msg.contains("allocated outside a claim's scope") {
        return false;
    }
    msg.contains("one lane's state and the KV runway need")
        || msg.contains("floors of the memory plan require")
        || (msg.contains("--max-context") && msg.contains("exceeds the"))
        || (msg.contains("paged_cache_memory_mb") && msg.contains("exceeds the"))
        || msg.contains("exceed memory governor limit")
        || msg.contains("macOS is short of memory")
        || msg.contains("the KV pool's runway")
        || msg.contains("engine memory budget exceeded")
        || msg.contains("host memory reserve protected")
        || msg.contains("Metal driver rejected allocation")
        || msg.contains("Metal returned a nil")
        || crate::engine::governor::is_gpu_out_of_memory(msg)
        || msg.to_ascii_lowercase().contains("out of memory")
}

/// Planned serving capacity tuple (`effective_window_tokens`, `lanes`) captured from
/// [`Inkling2PoolPlan`] to ensure optional weights (the ~247 MiB Q4 draft `lm_head`) never
/// silently reduce usable context length or concurrent decode lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedCapacity {
    pub effective_window_tokens: u32,
    pub lanes: u32,
}

impl PlannedCapacity {
    pub fn from_pool_plan(plan: &Inkling2PoolPlan) -> Self {
        Self {
            effective_window_tokens: plan.effective_window_tokens,
            lanes: plan.lanes,
        }
    }

    fn preserves(self, baseline: Self) -> bool {
        self.effective_window_tokens >= baseline.effective_window_tokens
            && self.lanes >= baseline.lanes
    }
}

/// Returns `Some((planned, baseline))` when a resident optional Q4 draft `lm_head` reduced
/// planned context window or decode lanes strictly below `q4_baseline`, allowing startup to
/// skip KV pool allocation, evict & disable the Q4 head, and retry at full capacity.
pub fn reduced_capacity_for_q4_head(
    plan: &Inkling2PoolPlan,
    q4_baseline: Option<PlannedCapacity>,
    q4_head_resident: bool,
) -> Option<(PlannedCapacity, PlannedCapacity)> {
    if !q4_head_resident {
        return None;
    }
    let baseline = q4_baseline?;
    let planned = PlannedCapacity::from_pool_plan(plan);
    (!planned.preserves(baseline)).then_some((planned, baseline))
}

/// Outcome of one startup KV planning attempt before or after pool allocation.
#[derive(Debug)]
pub enum KvPlanAttempt<T> {
    /// Planning and pool allocation succeeded with acceptable serving capacity.
    Ready(T),
    /// Planning succeeded, but resident optional weights (the Q4 draft `lm_head`) reduced
    /// planned context tokens or concurrent lanes below `baseline`; KV pools were NOT
    /// allocated so the caller can evict & disable the optional Q4 head and retry.
    ReducedCapacity {
        planned: PlannedCapacity,
        baseline: PlannedCapacity,
    },
}

/// Execute startup KV planning & pool allocation with bounded automatic draft step-down on
/// memory/fit failures or optional-Q4-head capacity reductions:
/// - `Explicit` / `AutoDflash2` with resident optional Q4 draft `lm_head` -> if planning fails
///   with a memory/fit error OR succeeds with strictly smaller capacity than the target-`lm_head`
///   baseline (`KvPlanAttempt::ReducedCapacity`), evict & disable the optional Q4 draft `lm_head`
///   first (before allocating KV pools for a reduced plan) and retry with the same DFlash2 draft
///   using the target `lm_head`.
/// - `AutoDflash2` (after Q4 head eviction or if none was built) -> release DFlash2 -> try
///   bundled `AutoDspark` (or `None` if absent) -> retry.
/// - `AutoDspark` -> release DSpark -> retry as `None` (pure autoregressive).
/// - `Explicit` (without a resident Q4 draft `lm_head`, or still failing after eviction) /
///   `None` -> propagate errors immediately.
/// - Non-memory/structural errors -> propagate immediately without evicting or releasing any draft.
pub fn plan_kv_with_auto_draft_fallback<C, T>(
    ctx: &mut C,
    mut draft_kind: LoadedDraftKind,
    mut plan_fn: impl FnMut(&C, LoadedDraftKind) -> Result<KvPlanAttempt<T>>,
    mut drop_draft_lm_head_q4_fn: impl FnMut(&mut C) -> bool,
    mut drop_dflash2_fn: impl FnMut(&mut C),
    mut try_load_dspark_fn: impl FnMut(&mut C) -> LoadedDraftKind,
    mut drop_dspark_fn: impl FnMut(&mut C),
) -> Result<(T, LoadedDraftKind)> {
    loop {
        match plan_fn(ctx, draft_kind) {
            Ok(KvPlanAttempt::Ready(planned)) => return Ok((planned, draft_kind)),
            Ok(KvPlanAttempt::ReducedCapacity { planned, baseline }) => {
                if matches!(
                    draft_kind,
                    LoadedDraftKind::Explicit | LoadedDraftKind::AutoDflash2
                ) && drop_draft_lm_head_q4_fn(ctx)
                {
                    tracing::warn!(
                        "Inkling2 DFlash2 with optional Q4 draft lm_head reduced planned capacity \
                         from {} tokens / {} lanes to {} tokens / {} lanes; evicting and disabling \
                         optional Q4 draft lm_head and retrying KV planning with target lm_head",
                        baseline.effective_window_tokens,
                        baseline.lanes,
                        planned.effective_window_tokens,
                        planned.lanes,
                    );
                    continue;
                }
                return Err(Error::from_reason(format!(
                    "Inkling2 KV plan reduced capacity ({} tokens / {} lanes vs baseline {} tokens / {} lanes) without an evictable optional Q4 draft lm_head",
                    planned.effective_window_tokens,
                    planned.lanes,
                    baseline.effective_window_tokens,
                    baseline.lanes,
                )));
            }
            Err(err) => {
                if is_memory_or_fit_error(&err)
                    && matches!(
                        draft_kind,
                        LoadedDraftKind::Explicit | LoadedDraftKind::AutoDflash2
                    )
                    && drop_draft_lm_head_q4_fn(ctx)
                {
                    tracing::warn!(
                        "Inkling2 DFlash2 with optional Q4 draft lm_head does not fit memory/KV budget ({err}); evicting and disabling optional Q4 draft lm_head and retrying KV planning with DFlash2 using target lm_head"
                    );
                    continue;
                }
                match draft_kind {
                    LoadedDraftKind::AutoDflash2 if is_memory_or_fit_error(&err) => {
                        tracing::warn!(
                            "Auto-discovered Inkling2 DFlash2 draft does not fit memory/KV budget ({err}); releasing DFlash2 and retrying with bundled DSpark / AR fallback"
                        );
                        drop_dflash2_fn(ctx);
                        draft_kind = match try_load_dspark_fn(ctx) {
                            LoadedDraftKind::AutoDspark => LoadedDraftKind::AutoDspark,
                            _ => LoadedDraftKind::None,
                        };
                    }
                    LoadedDraftKind::AutoDspark if is_memory_or_fit_error(&err) => {
                        tracing::warn!(
                            "Auto-discovered Inkling2 DSpark draft does not fit memory/KV budget ({err}); releasing DSpark and retrying as pure autoregressive"
                        );
                        drop_dspark_fn(ctx);
                        draft_kind = LoadedDraftKind::None;
                    }
                    _ => return Err(err),
                }
            }
        }
    }
}

/// Auto-discover, load, and materialize a bundled/colocated Inkling2 DSpark draft
/// (`mtp.safetensors` or `dspark-*.gguf`) into `inner`, logging warnings and soft-falling back
/// to `(LoadedDraftKind::None, None)` on any discovery, load, or materialization error.
fn load_auto_dspark_into(
    inner: &mut Inkling2Inner,
    source_dir: &Path,
    asset_dir: &Path,
    is_gguf: bool,
) -> (LoadedDraftKind, Option<WeightsResident>) {
    load_auto_dspark_into_with(inner, source_dir, asset_dir, is_gguf, materialize_weights)
}

fn load_auto_dspark_into_with(
    inner: &mut Inkling2Inner,
    source_dir: &Path,
    asset_dir: &Path,
    is_gguf: bool,
    mut materialize_dspark: impl FnMut(&[&MxArray]) -> Result<WeightsResident>,
) -> (LoadedDraftKind, Option<WeightsResident>) {
    let dspark_candidates =
        match resolve_inkling2_dspark_candidates(source_dir, asset_dir, is_gguf, None) {
            Ok(candidates) => candidates,
            Err(err) => {
                tracing::warn!("Skipping auto-discovered Inkling2 DSpark candidates: {err}");
                return (LoadedDraftKind::None, None);
            }
        };
    for draft_path in &dspark_candidates {
        let t_draft = std::time::Instant::now();
        match Inkling2DsparkModel::load_auto(draft_path, &inner.config, &inner.lm_head) {
            Ok(mut draft) => {
                let mat_res = {
                    let dspark_arrays = draft.weight_arrays();
                    let dspark_refs: Vec<&MxArray> = dspark_arrays.iter().collect();
                    materialize_dspark(&dspark_refs)
                };
                match mat_res.and_then(|res| {
                    draft.ensure_cuda_device()?;
                    Ok(res)
                }) {
                    Ok(dspark_resident) => {
                        synchronize_and_clear_cache();
                        tracing::info!(
                            "Inkling2 DSpark auto-loaded from {} in {:.2}s (layers={}, block_size={}, markov_rank={}, taps={:?}, weights={:.1} MiB)",
                            draft_path.display(),
                            t_draft.elapsed().as_secs_f64(),
                            draft.config.num_hidden_layers,
                            draft.config.block_size,
                            draft.config.markov_rank,
                            draft.config.target_layer_ids,
                            draft.weight_bytes() as f64 / (1024.0 * 1024.0),
                        );
                        inner.dspark = Some(draft);
                        return (LoadedDraftKind::AutoDspark, Some(dspark_resident));
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Failed to materialize auto-discovered Inkling2 DSpark draft '{}' ({err}); releasing DSpark and falling back",
                            draft_path.display()
                        );
                        drop(draft);
                        inner.dspark = None;
                        synchronize_and_clear_cache();
                    }
                }
            }
            Err(err) => {
                tracing::warn!(
                    "Skipping auto-discovered Inkling2 DSpark draft '{}' (trying next candidate if any): {err}",
                    draft_path.display()
                );
            }
        }
    }
    (LoadedDraftKind::None, None)
}

/// Load and materialize an Inkling-2-Mini speculative drafter into `inner` following exact
/// precedence:
/// - Explicit `"none"` / `"off"` / `""` -> disables both DFlash2 and DSpark (ignores `auto_draft_path`).
/// - Explicit path `P` (ignores `auto_draft_path`):
///   - If `is_dflash2_dir(P)` -> load & materialize DFlash2 (hard error on failure).
///   - Else -> resolve, load & materialize DSpark (hard error on failure).
/// - Auto-discovery (`explicit == None && auto_load_draft`):
///   1. Colocated `<modelDir>/draft/` DFlash2 companion
///   2. External auto-discovered companion (`auto_draft_path`), if present
///   3. Sibling `<parent(modelDir)>/inkling-2-mini-dflash2/` (or shape-matching sibling DFlash2 dir)
///   4. Bundled/colocated DSpark (`mtp.safetensors` / `dspark-*.gguf`)
///   5. Pure AR fallback (soft fallback on incompatible/corrupt/OOM auto-discovered drafts).
///
/// Returns `(LoadedDraftKind, Option<WeightsResident>)`, where the `WeightsResident` carries
/// DSpark's materialization witness when DSpark is attached so callers can fold it into the
/// backbone witness or drop it if DSpark is later released during KV-fit fallback. (`load_dflash2`
/// already materializes DFlash2 weights internally.)
#[allow(clippy::too_many_arguments)]
pub fn load_inkling2_draft_into(
    inner: &mut Inkling2Inner,
    source_dir: &Path,
    asset_dir: &Path,
    is_gguf: bool,
    explicit: Option<&str>,
    auto_draft_path: Option<&str>,
    auto_load_draft: bool,
    prebuild_q4_draft_head: bool,
) -> Result<(LoadedDraftKind, Option<WeightsResident>)> {
    load_inkling2_draft_into_with(
        inner,
        source_dir,
        asset_dir,
        is_gguf,
        explicit,
        auto_draft_path,
        auto_load_draft,
        prebuild_q4_draft_head,
        load_dflash2,
        materialize_weights,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn load_inkling2_draft_into_with(
    inner: &mut Inkling2Inner,
    source_dir: &Path,
    asset_dir: &Path,
    is_gguf: bool,
    explicit: Option<&str>,
    auto_draft_path: Option<&str>,
    auto_load_draft: bool,
    prebuild_q4_draft_head: bool,
    mut load_dflash2_fn: impl FnMut(
        &Path,
    ) -> Result<(crate::models::qwen3_5::dflash2::DFlash2Model, u64)>,
    mut materialize_dspark: impl FnMut(&[&MxArray]) -> Result<WeightsResident>,
) -> Result<(LoadedDraftKind, Option<WeightsResident>)> {
    let target_shape = inner.draft_target_shape();

    if let Some(raw) = explicit {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return Ok((LoadedDraftKind::None, None));
        }
        let explicit_path = Path::new(trimmed);
        if is_dflash2_dir(explicit_path) {
            let t_draft = std::time::Instant::now();
            read_dflash2_config(explicit_path)?.validate_target(target_shape)?;
            let (mut draft, bytes) = match load_dflash2_fn(explicit_path) {
                Ok(loaded) => loaded,
                Err(err) => {
                    synchronize_and_clear_cache();
                    return Err(err);
                }
            };
            draft.validate_target(target_shape)?;
            draft.configure_inkling2_execution(target_shape);
            if crate::accelerator::cuda_ops_available() {
                draft.configure_dense_execution();
            }
            // Eagerly materialize and budget the optional Q4 draft lm_head when requested
            // (`load_from_dir` / non-paged paths); `load_model_with_options` defers this
            // until right after its pure-arithmetic baseline capacity probe.
            let draft_head_bytes = if prebuild_q4_draft_head {
                draft.prebuild_draft_af4g64_head(&inner.lm_head)
            } else {
                0
            };
            synchronize_and_clear_cache();
            let verified_identity = match draft.context_fusion_fingerprint() {
                Ok(fp) => Some(fp),
                Err(err) => {
                    tracing::warn!(
                        "Inkling2 DFlash2 failed to fingerprint loaded fusion weights from '{}': {err}; disabling persistent StateDisk identity",
                        explicit_path.display()
                    );
                    None
                }
            };
            tracing::info!(
                "Inkling2 DFlash2 loaded from {} in {:.2}s (block_size={}, taps={:?}, softcap={:?}, weights={:.1} MiB, draft_lm_head={:.1} MiB)",
                explicit_path.display(),
                t_draft.elapsed().as_secs_f64(),
                draft.config.block_size,
                draft.config.target_layers,
                draft.config.final_logit_softcapping,
                draft
                    .weight_bytes
                    .max(bytes.saturating_add(draft_head_bytes)) as f64
                    / (1024.0 * 1024.0),
                draft_head_bytes as f64 / (1024.0 * 1024.0),
            );
            inner.dflash2 = Some(draft);
            inner.dflash2_identity = verified_identity;
            return Ok((LoadedDraftKind::Explicit, None));
        }

        let candidates =
            resolve_inkling2_dspark_candidates(source_dir, asset_dir, is_gguf, Some(trimmed))?;
        let mut last_err: Option<Error> = None;
        for draft_path in &candidates {
            let t_draft = std::time::Instant::now();
            match Inkling2DsparkModel::load_auto(draft_path, &inner.config, &inner.lm_head) {
                Ok(mut draft) => {
                    let mat_res = {
                        let dspark_arrays = draft.weight_arrays();
                        let dspark_refs: Vec<&MxArray> = dspark_arrays.iter().collect();
                        materialize_dspark(&dspark_refs)
                    };
                    let dspark_resident = match mat_res.and_then(|res| {
                        draft.ensure_cuda_device()?;
                        Ok(res)
                    }) {
                        Ok(res) => res,
                        Err(err) => {
                            drop(draft);
                            synchronize_and_clear_cache();
                            return Err(err);
                        }
                    };
                    synchronize_and_clear_cache();
                    tracing::info!(
                        "Inkling2 DSpark loaded from {} in {:.2}s (layers={}, block_size={}, markov_rank={}, taps={:?}, weights={:.1} MiB)",
                        draft_path.display(),
                        t_draft.elapsed().as_secs_f64(),
                        draft.config.num_hidden_layers,
                        draft.config.block_size,
                        draft.config.markov_rank,
                        draft.config.target_layer_ids,
                        draft.weight_bytes() as f64 / (1024.0 * 1024.0),
                    );
                    inner.dspark = Some(draft);
                    return Ok((LoadedDraftKind::Explicit, Some(dspark_resident)));
                }
                Err(err) => {
                    tracing::warn!(
                        "Skipping Inkling2 DSpark draft '{}' (trying next candidate if any): {err}",
                        draft_path.display()
                    );
                    last_err = Some(err);
                }
            }
        }
        if let Some(err) = last_err {
            return Err(err);
        }
        return Ok((LoadedDraftKind::None, None));
    }

    if !auto_load_draft {
        return Ok((LoadedDraftKind::None, None));
    }

    // 1, 2 & 3. Auto-discover DFlash2 (`<modelDir>/draft/` -> `auto_draft_path` ->
    // `<parent>/inkling-2-mini-dflash2/` and compatible siblings) ahead of bundled DSpark,
    // with soft fallback on any config/shape/weight/materialization error.
    for dflash_path in
        build_auto_dflash2_candidates(source_dir, asset_dir, target_shape, auto_draft_path)
    {
        let t_draft = std::time::Instant::now();
        match read_dflash2_config(&dflash_path)
            .and_then(|cfg| cfg.validate_target(target_shape))
            .and_then(|()| load_dflash2_fn(&dflash_path))
            .and_then(|(mut draft, bytes)| {
                draft.validate_target(target_shape)?;
                draft.configure_inkling2_execution(target_shape);
                if crate::accelerator::cuda_ops_available() {
                    draft.configure_dense_execution();
                }
                let draft_head_bytes = if prebuild_q4_draft_head {
                    draft.prebuild_draft_af4g64_head(&inner.lm_head)
                } else {
                    0
                };
                Ok((draft, bytes, draft_head_bytes))
            }) {
            Ok((draft, bytes, draft_head_bytes)) => {
                synchronize_and_clear_cache();
                let verified_identity = match draft.context_fusion_fingerprint() {
                    Ok(fp) => Some(fp),
                    Err(err) => {
                        tracing::warn!(
                            "Inkling2 DFlash2 failed to fingerprint auto-loaded fusion weights from '{}': {err}; disabling persistent StateDisk identity",
                            dflash_path.display()
                        );
                        None
                    }
                };
                tracing::info!(
                    "Inkling2 DFlash2 auto-loaded from {} in {:.2}s (block_size={}, taps={:?}, softcap={:?}, weights={:.1} MiB, draft_lm_head={:.1} MiB)",
                    dflash_path.display(),
                    t_draft.elapsed().as_secs_f64(),
                    draft.config.block_size,
                    draft.config.target_layers,
                    draft.config.final_logit_softcapping,
                    draft
                        .weight_bytes
                        .max(bytes.saturating_add(draft_head_bytes)) as f64
                        / (1024.0 * 1024.0),
                    draft_head_bytes as f64 / (1024.0 * 1024.0),
                );
                inner.dflash2 = Some(draft);
                inner.dflash2_identity = verified_identity;
                return Ok((LoadedDraftKind::AutoDflash2, None));
            }
            Err(err) => {
                synchronize_and_clear_cache();
                tracing::warn!(
                    "Skipping auto-discovered Inkling2 DFlash2 draft '{}' (trying next candidate): {err}",
                    dflash_path.display()
                );
            }
        }
    }

    // 4. Fall back to bundled/colocated DSpark (`mtp.safetensors` / `dspark-*.gguf`).
    Ok(load_auto_dspark_into_with(
        inner,
        source_dir,
        asset_dir,
        is_gguf,
        materialize_dspark,
    ))
}

fn load_sync(
    asset_dir: &Path,
    source_dir: &Path,
    preload_input: Option<PreloadInput>,
    gguf_vision_meta: Option<&HashMap<String, crate::utils::gguf::GgufMetaValue>>,
    is_gguf: bool,
    paged_cfg: Option<Inkling2PagedConfig>,
) -> Result<Inkling2Inner> {
    let mut model = load_weights_sync(asset_dir, preload_input, gguf_vision_meta, is_gguf)?;

    // Materialize target backbone weights cleanly without Metal watchdog timeout, dropping
    // cloned host-backed handles before promoting weights to CUDA device memory, before
    // attaching any auto-discovered draft.
    let _resident = materialize_and_promote_weights(&mut model)?;
    synchronize_and_clear_cache();

    // Auto-discover DFlash2 (`draft/` -> sibling `inkling-2-mini-dflash2/`) before bundled DSpark
    // (`mtp.safetensors` / `dspark-*.gguf`), falling back cleanly to pure AR if none load.
    // `load_from_dir` / `load_sync` does not run `load_model_with_options`'s memory-planned phase,
    // so keep eagerly prebuilding the optional Q4 draft lm_head here.
    let (_draft_kind, _draft_resident) = load_inkling2_draft_into(
        &mut model, source_dir, asset_dir, is_gguf, None, None, true, true,
    )?;

    // Initialize block-paged hybrid KV runtime on Metal or CUDA (default INT8 32-token KTM).
    if inkling2_paged_backend_enabled() {
        let effective_cfg =
            paged_cfg.unwrap_or_else(|| Inkling2PagedConfig::default_for_config(&model.config));
        let mut rt = Inkling2PagedRuntime::new_with_recency(
            &model.config,
            effective_cfg,
            Arc::clone(&model.cache_recency),
        )?;
        let geom = super::state_disk::Inkling2StateGeometry::from_coordinator_with_draft(
            &model.config,
            &rt.coordinator,
            model.dflash2.as_ref().map(|d| &d.config),
        )?;
        rt.state_store.set_geometry(geom);
        model.paged = Some(rt);
    }
    if !model.use_cuda_fast() {
        model.cuda_kv_format = super::cuda_kv::Inkling2CudaKvFormat::Bf16;
    }

    Ok(model)
}

/// Materialize all resident weights and immediately drop the temporary cloned
/// `MxArray` handles before calling `ensure_cuda_device_weights()` so old
/// host-backed buffers can be freed incrementally during promotion instead of
/// holding both host and device copies simultaneously (~2x peak load RAM).
pub fn materialize_and_promote_weights(inner: &mut Inkling2Inner) -> Result<WeightsResident> {
    let resident = {
        let weight_arrays = inner.weight_arrays();
        let weight_refs: Vec<&MxArray> = weight_arrays.iter().collect();
        materialize_weights(&weight_refs)?
    };
    inner.ensure_cuda_device_weights()?;
    Ok(resident)
}

/// Opt-in Splash-style CUDA load-time quantization of dense BF16 attention projections
/// (`q/k/v/rel/gate/o_proj`) and `lm_head` to exact symmetric `Q8_0` (`SymQ8`, Float16
/// scales, zero biases).
///
/// Active ONLY when CUDA is available AND `MLX_INKLING2_BF16_PROJ_Q8` is set to
/// `1|true|on|yes` (default OFF -> 100% lossless BF16). Never touches macOS Metal.
#[inline]
pub fn bf16_proj_q8_cuda_enabled() -> bool {
    if !crate::accelerator::cuda_ops_available() {
        return false;
    }
    std::env::var("MLX_INKLING2_BF16_PROJ_Q8").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

/// Quantize a bias-free dense BF16 [`Linear`] `[N, K]` (`N >= 256`, `K >= 256`, `K % 32 == 0`)
/// into exact symmetric `Q8_0` (`QuantizedLinear` with `bits=8, group_size=32, mode="affine"`,
/// `Float16` scales, `biases=None`, `is_symmetric_q8() == true`), evaluating in row chunks of at
/// most `chunk_rows` to cap transient VRAM on large matrices such as `lm_head` (`[201024, 2304]`).
///
/// Byte encoding matches CUDA `SymQ8` (`affine_q8_few.cu.inc`, `inkling2_lm_head.cu.inc`):
/// `byte = (clamp(round(w / scale), -127, 127) + 128) as u8` packed little-endian into `Uint32`
/// (`w_i8 = (int8_t)(byte ^ 0x80)`, `val = scale * w_i8`). Returns `Ok(None)` when ineligible
/// (tiny projections like `sink_proj`/`k_conv_proj`/`v_conv_proj`, biased, non-BF16, or scales
/// outside exact F16 symmetric range).
pub fn quantize_bf16_linear_to_symq8_with_chunk(
    lin: &Linear,
    chunk_rows: i64,
) -> Result<Option<QuantizedLinear>> {
    if lin.get_bias().is_some() || chunk_rows <= 0 {
        return Ok(None);
    }
    let w = lin.get_weight();
    if w.dtype()? != DType::BFloat16 {
        return Ok(None);
    }
    let shape = w.shape()?;
    if shape.len() != 2 {
        return Ok(None);
    }
    let n = shape[0];
    let k = shape[1];
    if n < 256 || k < 256 || k % 32 != 0 {
        return Ok(None);
    }

    const GROUP_SIZE: i64 = 32;
    let groups = k / GROUP_SIZE;
    let zero_f32 = MxArray::scalar_float(0.0)?;
    let one_f32 = MxArray::scalar_float(1.0)?;

    let quantize_chunk = |w_chunk: &MxArray, rows: i64| -> Result<(MxArray, MxArray)> {
        let w_g = w_chunk
            .astype(DType::Float32)?
            .reshape(&[rows, groups, GROUP_SIZE])?;
        let amax = w_g.abs()?.max(Some(&[-1]), Some(true))?;
        let scale_f16_3d = amax.div_scalar(127.0)?.astype(DType::Float16)?;
        let scale_f32 = scale_f16_3d.astype(DType::Float32)?;
        let has_scale = scale_f32.greater(&zero_f32)?;
        let safe_scale = has_scale.where_(&scale_f32, &one_f32)?;
        let q_scaled = has_scale.where_(&w_g.div(&safe_scale)?, &zero_f32)?;
        let q_u8 = q_scaled
            .round()?
            .clip(Some(-127.0), Some(127.0))?
            .add_scalar(128.0)?
            .astype(DType::Uint8)?
            .reshape(&[rows, k])?;
        let w_u32 = q_u8.view(DType::Uint32)?;
        let scales_2d = scale_f16_3d.reshape(&[rows, groups])?;
        Ok((w_u32, scales_2d))
    };

    let (weight, scales) = if n <= chunk_rows {
        let (w_u32, s_f16) = quantize_chunk(&w, n)?;
        MxArray::eval_arrays(&[&w_u32, &s_f16])?;
        (w_u32, s_f16)
    } else {
        let n_chunks = (n as usize).div_ceil(chunk_rows as usize);
        let mut w_chunks = Vec::with_capacity(n_chunks);
        let mut s_chunks = Vec::with_capacity(n_chunks);
        let mut start = 0i64;
        while start < n {
            let end = (start + chunk_rows).min(n);
            let sub = w.slice_axis(0, start, end)?;
            let (w_c, s_c) = quantize_chunk(&sub, end - start)?;
            MxArray::eval_arrays(&[&w_c, &s_c])?;
            w_chunks.push(w_c);
            s_chunks.push(s_c);
            start = end;
        }
        let w_refs: Vec<&MxArray> = w_chunks.iter().collect();
        let s_refs: Vec<&MxArray> = s_chunks.iter().collect();
        let w_cat = MxArray::concatenate_many(w_refs, Some(0))?;
        let s_cat = MxArray::concatenate_many(s_refs, Some(0))?;
        MxArray::eval_arrays(&[&w_cat, &s_cat])?;
        (w_cat, s_cat)
    };

    let biases = scales
        .astype(DType::Float32)?
        .mul_scalar(-128.0)?
        .astype(DType::Float16)?;
    let mut ql = QuantizedLinear::new(
        weight,
        scales,
        Some(biases),
        None,
        32,
        8,
        DEFAULT_QUANT_MODE.to_string(),
    );
    if !ql.try_compact_symmetric_q8_f16()? {
        return Ok(None);
    }
    Ok(Some(ql))
}

/// Quantize a bias-free dense BF16 [`Linear`] `[N, K]` (`N >= 256`, `K >= 256`, `K % 32 == 0`)
/// into exact symmetric `Q8_0` (`SymQ8`) using a 16384-row chunk cap.
pub fn quantize_bf16_linear_to_symq8(lin: &Linear) -> Result<Option<QuantizedLinear>> {
    quantize_bf16_linear_to_symq8_with_chunk(lin, 16384)
}

/// On CUDA with `MLX_INKLING2_BF16_PROJ_Q8=1`, quantize eligible dense BF16 `LinearProj`
/// instances (`N >= 256`, `K >= 256`, `K % 32 == 0`, bias-free) to exact `SymQ8` at load time.
/// No-op off CUDA, on macOS Metal, when unset (default), on already-quantized weights, or on
/// tiny projections (`sink_proj`, `k_conv_proj`, `v_conv_proj`).
fn maybe_quantize_bf16_proj_to_symq8_cuda(proj: &mut LinearProj) -> Result<()> {
    if !bf16_proj_q8_cuda_enabled() {
        return Ok(());
    }
    let LinearProj::Standard(lin) = proj else {
        return Ok(());
    };
    if let Some(ql) = quantize_bf16_linear_to_symq8(lin)? {
        *proj = LinearProj::Quantized(ql);
    }
    Ok(())
}

pub fn load_weights_sync(
    asset_dir: &Path,
    preload_input: Option<PreloadInput>,
    gguf_vision_meta: Option<&HashMap<String, crate::utils::gguf::GgufMetaValue>>,
    is_gguf: bool,
) -> Result<Inkling2Inner> {
    let config_path = asset_dir.join("config.json");
    let config_raw = fs::read_to_string(&config_path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to read Inkling2 config at {}: {e}",
            config_path.display()
        ))
    })?;
    let mut config = Inkling2Config::from_json_str(&config_raw, is_gguf)?;
    if config.vision_config.is_none()
        && let Some(meta) = gguf_vision_meta
    {
        config.vision_config = Some(Inkling2VisionConfig::from_gguf_metadata(
            meta,
            config.hidden_size,
        ));
    }

    let mut gguf = GgufPreloadGuard::load(preload_input.as_ref())?;

    let load_vision = config.vision_config.is_some()
        || gguf
            .preload
            .as_ref()
            .is_some_and(|p| !p.companion.is_empty());
    let raw_params = load_checkpoint(asset_dir, load_vision, gguf.preload.as_mut())?;
    drop(gguf.preload.take());

    // Detect SafeTensors converter layout on RAW keys BEFORE prefix stripping.
    let layout = if is_gguf {
        Inkling2CheckpointLayout::Canonical
    } else {
        detect_inkling2_safetensors_layout(&raw_params)
    };

    // Strip leading wrapper prefixes (`model.language_model.model.`, `model.language_model.`,
    // `language_model.model.`, `language_model.`, `model.`) while keeping vision keys cleanly
    // addressable for `normalize_inkling2_vision_params`.
    let mut params = strip_inkling2_wrapper_prefixes(raw_params);

    // Normalize SafeTensors text layouts (`Release`, `oMLX`, `mlx-vlm`, `mlx-lm`) into the
    // canonical Inkling2 namespace and set authoritative `gate_up_interleaved` from layout.
    let st_norm = if !is_gguf {
        let norm = normalize_inkling2_safetensors_params(&mut params, layout, &config)?;
        if let Some(interleaved) = norm.gate_up_interleaved {
            config.gate_up_interleaved = interleaved;
        }
        // Normalize vision tower keys independently of text layout; on quantized or
        // unsupported vision weights, log a warning and fall back to text-only mode.
        if let Err(err) = normalize_inkling2_vision_params(&mut params, &config) {
            tracing::warn!(
                "Inkling2: vision tower unavailable ({err}); continuing in text-only mode"
            );
            params.retain(|k, _| {
                !k.starts_with("visual.")
                    && !k.starts_with("vision_tower.")
                    && !k.starts_with("vision_projector.")
            });
            config.vision_config = None;
        }
        norm
    } else {
        Inkling2StNormResult::default()
    };

    let (default_bits, default_group_size, default_mode, mut per_layer_quant) =
        load_quant_settings_from_disk(asset_dir, 8, 32)?;
    if !is_gguf {
        remap_inkling2_per_layer_quant(&mut per_layer_quant, layout, &st_norm, &config)?;
        infer_unregistered_2d_fp_quant_overrides(&params, &mut per_layer_quant)?;
    }
    let default_plq = PerLayerQuant {
        bits: default_bits,
        group_size: default_group_size,
        mode: default_mode.unwrap_or(PerLayerMode::Affine),
        layout: Default::default(),
        input_amax: None,
    };

    let hidden_size = config.hidden_size;
    let padded_vocab = config.effective_padded_vocab_size();
    let inv_sqrt_d = 1.0_f64 / (hidden_size as f64).sqrt();

    // 1. Embeddings & embed_norm (keep packed embedding sidecars intact; supports Affine,
    // MXFP4/MXFP8/NVFP4, K-quants such as Q6_K, and dense floating weights).
    let mut embed_tokens = Embedding::new(padded_vocab as u32, hidden_size as u32)?;
    load_inkling2_embedding(&mut embed_tokens, &params, &per_layer_quant, default_plq)?;
    let embed_norm =
        load_dense_or_dequant_f32(&params, "embed_norm", &per_layer_quant, default_plq)?;

    // 2. Output head & output AttnRes query (`[1, D]` row-major & `[D, 1]` transposed FP32)
    let output_res_query =
        load_dense_or_dequant_f32(&params, "output_res_query", &per_layer_quant, default_plq)?
            .reshape(&[1, hidden_size as i64])?
            .mul_scalar(inv_sqrt_d)?;
    let output_res_query_t = output_res_query.transpose(None)?;
    let output_norm = load_dense_or_dequant_f32(&params, "norm", &per_layer_quant, default_plq)?;
    let mut lm_head = LinearProj::Standard(Linear::new(
        hidden_size as u32,
        padded_vocab as u32,
        Some(false),
    )?);
    load_inkling2_linear_proj(
        &mut lm_head,
        &params,
        "lm_head",
        &per_layer_quant,
        default_plq,
    )?;
    // Compact exact symmetric GGUF Q8_0 (`biases == -128 * scales`) to native Float16 scales
    // with zero biases (4x less sidecar DRAM), falling back to F32 hoisting for asymmetric affine.
    lm_head.try_compact_symmetric_q8_or_promote_f32(DType::BFloat16)?;
    maybe_quantize_bf16_proj_to_symq8_cuda(&mut lm_head)?;
    let lm_head_bf16_unpadded = if let LinearProj::Standard(ref lin) = lm_head
        && lin.get_bias().is_none()
    {
        let w = lin.get_weight();
        let unpadded = config.effective_unpadded_vocab_size();
        let vocab_cols = w.shape_at(0)? as usize;
        if w.dtype()? == DType::BFloat16 && unpadded < vocab_cols {
            Some(w.slice_axis(0, 0, unpadded as i64)?)
        } else {
            None
        }
    } else {
        None
    };

    // Global cross-pass message queries (Unsloth GGUF & Release SafeTensors format) —
    // dequantize ONCE before the physical layer loop.
    let global_loop_res =
        try_load_dense_or_dequant_f32(&params, "loop_res_query", &per_layer_quant, default_plq)?;
    let global_loop_kv_res =
        try_load_dense_or_dequant_f32(&params, "loop_kv_res_query", &per_layer_quant, default_plq)?;

    // 3. Build physical layers `0..num_physical_layers`
    let n_phys = config.num_physical_layers();
    let mut layers = Vec::with_capacity(n_phys);
    for phys in 0..n_phys {
        let layer = build_physical_layer(
            phys,
            &config,
            &params,
            &per_layer_quant,
            default_plq,
            inv_sqrt_d,
            global_loop_res.as_ref(),
            global_loop_kv_res.as_ref(),
        )?;
        layers.push(layer);
    }

    // 4. Optional Vision Encoder (`mmproj-BF16/F32/Q8_0.gguf` or SafeTensors)
    let vision_encoder = if params.contains_key("vision_tower.patch_embed.weight") {
        let vcfg = config
            .vision_config
            .clone()
            .unwrap_or_else(|| Inkling2VisionConfig {
                projection_dim: hidden_size,
                ..Inkling2VisionConfig::default()
            });
        match build_vision_encoder(&vcfg, &params, hidden_size) {
            Ok(encoder) => Some(encoder),
            Err(err) => {
                tracing::warn!(
                    "Inkling2: vision tower unavailable ({err}); continuing in text-only mode"
                );
                config.vision_config = None;
                None
            }
        }
    } else {
        config.vision_config = None;
        None
    };

    // 5. Optional Tokenizer
    let tok_path = asset_dir.join("tokenizer.json");
    let tokenizer = if tok_path.is_file() {
        Some(Arc::new(
            Qwen3Tokenizer::from_file(&tok_path).map_err(Error::from_reason)?,
        ))
    } else {
        None
    };

    let cuda_kv_format = if super::cuda_forward::cuda_fast_supported_for(&config) {
        super::cuda_kv::Inkling2CudaKvFormat::resolve(None)
    } else {
        super::cuda_kv::Inkling2CudaKvFormat::Bf16
    };

    let model = Inkling2Inner {
        config,
        embed_tokens,
        embed_norm,
        layers,
        output_res_query,
        output_res_query_t,
        output_norm,
        lm_head,
        lm_head_bf16_unpadded,
        vision_encoder,
        tokenizer,
        dspark: None,
        dflash2: None,
        dflash2_identity: None,
        dspark_turn_contexts: HashMap::new(),
        cuda_dflash2_ctx: None,
        cuda_verify_budget: crate::models::qwen3_5::verify_tree::VerifyBudget::new(),
        cuda_lookup_acceptance: crate::models::qwen3_5::verify_tree::LookupAcceptance::new(),
        cuda_dspark_ctx: None,
        scheduled_dspark: Inkling2ScheduledDsparkStates::default(),
        paged: None,
        flat_cache: None,
        cuda_cache: None,
        cuda_kv_format,
        cached_token_history: Vec::new(),
        cached_image_key: None,
        turn_cancel: None,
        model_id: next_inkling2_model_id(),
        memory_plan: None,
        memory_registration: None,
        wired: None,
        cache_recency: Arc::new(CacheRecency::new()),
        decode_share: default_decode_share(),
        max_context: None,
        activations: Activations::Auto,
        disk_options: DiskTierOptions::default(),
        prefill_runs: HashMap::new(),
    };

    Ok(model)
}

#[allow(clippy::too_many_arguments)]
pub fn build_physical_layer(
    phys: usize,
    config: &Inkling2Config,
    params: &HashMap<String, MxArray>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    inv_sqrt_d: f64,
    global_loop_res: Option<&MxArray>,
    global_loop_kv_res: Option<&MxArray>,
) -> Result<Inkling2PhysicalLayer> {
    let prefix = format!("layers.{phys}");
    let is_local = config.is_local_physical(phys);
    let d = config.hidden_size;
    let n_heads = config.num_attention_heads;
    let n_kv = config.num_key_value_heads;
    let head_dim = config.head_dim;
    let d_rel = config.d_rel;
    let rel_extent = config.rel_extent;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let r_dim = n_heads * d_rel;

    // AttnRes queries (pre-scaled by `1 / sqrt(D)`, both row-major `[Q, D]` & transposed `[D, Q]` FP32)
    let attn_res_query = if let Some(q_raw) = try_load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.attn_res_query"),
        per_layer_quant,
        default_plq,
    )? {
        let expected_q = if is_local { 1 } else { 3 };
        Some(
            q_raw
                .reshape(&[expected_q, d as i64])?
                .mul_scalar(inv_sqrt_d)?,
        )
    } else if phys == 0 {
        None
    } else {
        return Err(Error::from_reason(format!(
            "Inkling2: missing {prefix}.attn_res_query.weight on physical layer {phys}"
        )));
    };
    let attn_res_query_t = match attn_res_query {
        Some(ref q) => Some(q.transpose(None)?),
        None => None,
    };

    let ffn_res_query = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.ffn_res_query"),
        per_layer_quant,
        default_plq,
    )?
    .reshape(&[1, d as i64])?
    .mul_scalar(inv_sqrt_d)?;
    let ffn_res_query_t = ffn_res_query.transpose(None)?;

    // Sublayer norms (kept in FP32 so hot-path RMSNorm never re-casts)
    let attn_inp_norm = if is_local {
        AttnInputNorm::Local(load_dense_or_dequant_f32(
            params,
            &format!("{prefix}.input_layernorm"),
            per_layer_quant,
            default_plq,
        )?)
    } else {
        let q_norm = load_dense_or_dequant_f32(
            params,
            &format!("{prefix}.self_attn.q_inp_norm"),
            per_layer_quant,
            default_plq,
        )?;
        let k_norm = load_dense_or_dequant_f32(
            params,
            &format!("{prefix}.self_attn.k_inp_norm"),
            per_layer_quant,
            default_plq,
        )?;
        let v_norm = load_dense_or_dequant_f32(
            params,
            &format!("{prefix}.self_attn.v_inp_norm"),
            per_layer_quant,
            default_plq,
        )?;
        let qkv_norm = MxArray::stack(vec![&q_norm, &k_norm, &v_norm], Some(0))?;
        AttnInputNorm::Global {
            q_norm,
            k_norm,
            v_norm,
            qkv_norm,
        }
    };
    let ffn_norm = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.post_attention_layernorm"),
        per_layer_quant,
        default_plq,
    )?;

    // Attention projections (compact exact symmetric Q8_0 to native F16 scales BEFORE row-concat fusion!)
    let load_proj = |sub: &str, in_f: usize, out_f: usize| -> Result<LinearProj> {
        let base = format!("{prefix}.self_attn.{sub}");
        let mut proj = LinearProj::Standard(Linear::new(in_f as u32, out_f as u32, Some(false))?);
        load_inkling2_linear_proj(&mut proj, params, &base, per_layer_quant, default_plq)?;
        proj.try_compact_symmetric_q8_or_promote_f32(DType::BFloat16)?;
        maybe_quantize_bf16_proj_to_symq8_cuda(&mut proj)?;
        Ok(proj)
    };

    let q_proj = load_proj("q_proj", d, q_dim)?;
    let k_proj = load_proj("k_proj", d, kv_dim)?;
    let v_proj = load_proj("v_proj", d, kv_dim)?;
    let rel_proj = load_proj("rel_proj", d, r_dim)?;
    let gate_proj = load_proj("gate_proj", d, q_dim)?;
    let sink_proj = load_proj("sink_proj", d, n_heads)?;
    let o_proj = load_proj("o_proj", q_dim, d)?;

    // ShortConv weights: dequantize if quantized and normalize F16 -> F32 so Metal
    // `mlx_inkling2_sconv_k4*` (`is_bf16_or_f32`) never crashes on F16 checkpoints.
    let k_conv = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.self_attn.k_conv"),
        per_layer_quant,
        default_plq,
    )?;
    let v_conv = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.self_attn.v_conv"),
        per_layer_quant,
        default_plq,
    )?;
    let post_conv = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.self_attn.post_conv"),
        per_layer_quant,
        default_plq,
    )?;

    let (k_conv_proj, v_conv_proj) = if !is_local {
        let dyn_out = n_kv * config.sconv_kernel_size;
        (
            Some(load_proj("k_conv_proj", d, dyn_out)?),
            Some(load_proj("v_conv_proj", d, dyn_out)?),
        )
    } else {
        (None, None)
    };

    // Clip weights and relative bias table
    let q_clip = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.self_attn.q_clip"),
        per_layer_quant,
        default_plq,
    )?
    .reshape(&[1, n_heads as i64, head_dim as i64])?;
    let rel_clip = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.self_attn.rel_clip"),
        per_layer_quant,
        default_plq,
    )?
    .reshape(&[1, n_heads as i64, d_rel as i64])?;
    let rel_bias_raw = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.self_attn.rel_bias"),
        per_layer_quant,
        default_plq,
    )?;
    let rb_shape = rel_bias_raw.shape()?;
    // GGUF loads `[rel_extent, d_rel]` (`[1024, 16]`); HF loads `[d_rel, rel_extent]` (`[16, 1024]`).
    let (rel_bias_t, rel_bias_w) = if rb_shape.as_ref() == [rel_extent as i64, d_rel as i64] {
        (rel_bias_raw.transpose(None)?, rel_bias_raw)
    } else if rb_shape.as_ref() == [d_rel as i64, rel_extent as i64] {
        let w = rel_bias_raw.transpose(None)?;
        (rel_bias_raw, w)
    } else {
        return Err(Error::from_reason(format!(
            "Inkling2: unexpected rel_bias shape {:?} on layer {phys} (expected [{rel_extent}, {d_rel}] or [{d_rel}, {rel_extent}])",
            rb_shape.as_ref()
        )));
    };
    // Ensure `rel_bias_w` is row-contiguous in memory (`[rel_extent, d_rel]`) for on-the-fly Metal dot.
    let rel_bias_w = rel_bias_w.copy()?;
    let qk_thresh_scalar = MxArray::scalar_float(config.qk_l2_clip_threshold)?;
    let rel_thresh_scalar = MxArray::scalar_float(config.rel_l2_clip_threshold)?;
    let one_scalar = MxArray::scalar_float(1.0)?;

    let mut self_attn = Inkling2Attention {
        num_heads: n_heads,
        num_kv_heads: n_kv,
        head_dim,
        d_rel,
        rel_extent,
        sliding_window: config.sliding_window,
        is_local,
        qk_l2_clip_threshold: config.qk_l2_clip_threshold,
        rel_l2_clip_threshold: config.rel_l2_clip_threshold,
        log_scaling_n_floor: config.log_scaling_n_floor,
        log_scaling_alpha: config.log_scaling_alpha,
        rms_norm_eps: config.rms_norm_eps as f32,
        q_proj,
        k_proj,
        v_proj,
        rel_proj,
        gate_proj,
        sink_proj,
        o_proj,
        fused_qrg: None,
        fused_qrgkv: None,
        fused_qrg_has_sink: false,
        fused_k_with_conv: None,
        fused_v_with_conv: None,
        k_conv,
        v_conv,
        post_conv,
        k_conv_proj,
        v_conv_proj,
        q_clip,
        rel_clip,
        rel_bias_t,
        rel_bias_w,
        qk_thresh_scalar,
        rel_thresh_scalar,
        one_scalar,
    };
    self_attn.try_fuse_projections()?;

    // MoE block (supports fused `gate_up_proj` and split `gate_proj` + `up_proj`,
    // fusing compatible split pairs BEFORE symmetric-Q8 compaction / BF16 promotion!)
    let router_weight = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.mlp.gate"),
        per_layer_quant,
        default_plq,
    )?;
    let router_bias = match params.get(&format!("{prefix}.mlp.gate.e_score_correction_bias")) {
        Some(b) => {
            ensure_dense_weight_floating(&format!("{prefix}.mlp.gate.e_score_correction_bias"), b)?;
            Some(if b.dtype()? == DType::Float32 {
                b.clone()
            } else {
                b.astype(DType::Float32)?
            })
        }
        None => None,
    };
    let (mut gate_up_proj, effective_gate_up_interleaved) = load_expert_gate_up(
        params,
        &prefix,
        per_layer_quant,
        default_plq,
        config.gate_up_interleaved,
    )?;
    let mut down_proj = load_expert_switch_proj(
        params,
        &format!("{prefix}.mlp.experts.down_proj"),
        per_layer_quant,
        default_plq,
    )?;
    down_proj.try_compact_symmetric_q8_or_promote_bf16()?;
    gate_up_proj.promote_outer_scale_to_f32()?;
    down_proj.promote_outer_scale_to_f32()?;
    let mlp_post_conv = load_dense_or_dequant_f32(
        params,
        &format!("{prefix}.mlp.post_conv"),
        per_layer_quant,
        default_plq,
    )?;
    let moe = Inkling2MoE::new(
        config.num_experts,
        config.num_experts_per_tok,
        config.effective_moe_intermediate_size(),
        config.route_scale,
        config.mlp_gate_softcap,
        config.mlp_up_softcap,
        effective_gate_up_interleaved,
        router_weight,
        router_bias,
        gate_up_proj,
        down_proj,
        mlp_post_conv,
    )?;

    // Optional Loop Controllers for core layers (`6..17`)
    let loop_ctrl = if let Some(core_idx) = config.core_offset(phys) {
        let msg_queries_raw = if let Some(per_layer) = try_load_dense_or_dequant_f32(
            params,
            &format!("{prefix}.loop_msg_query"),
            per_layer_quant,
            default_plq,
        )? {
            // Mainline `inkling2_loop`, oMLX, mlx-vlm, mlx-lm: already `[4, D]` in `[q, k, v, mlp]` order.
            per_layer.reshape(&[4, d as i64])?
        } else if let (Some(lq), Some(lkv)) = (global_loop_res, global_loop_kv_res) {
            // Unsloth `inkling2` / Release: `loop_res_query` `[2*C, D]` (`[2i]=attn, [2i+1]=mlp`)
            // and `loop_kv_res_query` `[2*C, D]` (`[2i]=k, [2i+1]=v`).
            let row0 = (2 * core_idx) as i64;
            let row1 = row0 + 1;
            let q_attn = lq.slice(&[row0, 0], &[row0 + 1, d as i64])?;
            let q_k = lkv.slice(&[row0, 0], &[row0 + 1, d as i64])?;
            let q_v = lkv.slice(&[row1, 0], &[row1 + 1, d as i64])?;
            let q_mlp = lq.slice(&[row1, 0], &[row1 + 1, d as i64])?;
            MxArray::concatenate_many(vec![&q_attn, &q_k, &q_v, &q_mlp], Some(0))?
        } else {
            return Err(Error::from_reason(format!(
                "Inkling2: missing loop message queries for core physical layer {phys}"
            )));
        };
        let msg_queries = msg_queries_raw.mul_scalar(inv_sqrt_d)?;

        let load_ctrl = |stream: &str| -> Result<LoopController> {
            let base = format!("{prefix}.loop_ctrl.{stream}");
            LoopController::new(
                load_dense_or_dequant_tensor(
                    params,
                    &format!("{base}.down_proj"),
                    per_layer_quant,
                    default_plq,
                    true,
                )?,
                load_dense_or_dequant_tensor(
                    params,
                    &format!("{base}.gain_proj"),
                    per_layer_quant,
                    default_plq,
                    true,
                )?,
                load_dense_or_dequant_tensor(
                    params,
                    &format!("{base}.forget_proj"),
                    per_layer_quant,
                    default_plq,
                    true,
                )?,
            )
        };
        Some(LoopLayerControllers::new(
            msg_queries,
            load_ctrl("q")?,
            load_ctrl("k")?,
            load_ctrl("v")?,
            load_ctrl("mlp")?,
        )?)
    } else {
        None
    };

    Ok(Inkling2PhysicalLayer {
        phys_idx: phys,
        is_local,
        rms_norm_eps: config.rms_norm_eps as f32,
        attn_res_query,
        attn_res_query_t,
        ffn_res_query,
        ffn_res_query_t,
        attn_inp_norm,
        ffn_norm,
        self_attn,
        moe,
        loop_ctrl,
    })
}

/// Load `embed_tokens` supporting Affine, MXFP4, MXFP8, NVFP4, all 14 GGUF K-quant/IQ
/// modes (e.g. Q6_K), optional outer scales (dequantized with outer scale applied because
/// `Embedding` packed storage has no `outer_scale` field), and dense floating weights.
fn load_inkling2_embedding(
    embed_tokens: &mut Embedding,
    params: &HashMap<String, MxArray>,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<()> {
    let has_outer_scale = params.contains_key("embed_tokens.scale")
        || params.contains_key("embed_tokens.global_scale")
        || params.contains_key("embed_tokens.weight_scale_2")
        || params.contains_key("embed_tokens.weight_global_scale");
    if has_outer_scale {
        let w_f32 = load_dense_or_dequant_tensor(
            params,
            "embed_tokens",
            per_layer_quant,
            default_plq,
            false,
        )?;
        let w_bf16 = if w_f32.dtype()? == DType::BFloat16 {
            w_f32
        } else {
            w_f32.astype(DType::BFloat16)?
        };
        return embed_tokens.load_weight(&w_bf16);
    }
    if params.contains_key("embed_tokens.scales") {
        let embed_plq = effective_plq_for("embed_tokens", per_layer_quant, default_plq, None);
        if is_kquant_mode(embed_plq.mode) {
            ensure_row_major_kquant_layout(embed_plq, "embed_tokens", FAMILY_NAME)?;
            let w = require_tensor(params, "embed_tokens.weight")?;
            let s = require_tensor(params, "embed_tokens.scales")?;
            let b = params.get("embed_tokens.biases").cloned();
            if w.dtype()? != DType::Uint32 {
                return Err(Error::from_reason(format!(
                    "Inkling2: K-quant embed_tokens.weight must be Uint32, got {:?}",
                    w.dtype()?
                )));
            }
            let s_dtype = s.dtype()?;
            let kq = kquant_mode_params_for_scales(embed_plq.mode, s_dtype).ok_or_else(|| {
                Error::from_reason(format!(
                    "Inkling2: embed_tokens K-quant mode {:?} has unsupported scales dtype {s_dtype:?}",
                    embed_plq.mode
                ))
            })?;
            if s_dtype != kq.scales_dtype {
                return Err(Error::from_reason(format!(
                    "Inkling2: embed_tokens K-quant mode {:?} expects {:?} scales, got {s_dtype:?}",
                    embed_plq.mode, kq.scales_dtype
                )));
            }
            let Some(ref b_arr) = b else {
                return Err(Error::from_reason(format!(
                    "Inkling2: K-quant embed_tokens ({:?}) missing mandatory .biases",
                    embed_plq.mode
                )));
            };
            if b_arr.dtype()? != DType::Float16 {
                return Err(Error::from_reason(format!(
                    "Inkling2: K-quant embed_tokens ({:?}) biases must be Float16, got {:?}",
                    embed_plq.mode,
                    b_arr.dtype()?
                )));
            }
            return embed_tokens.load_quantized_packed(
                &w,
                &s,
                b.as_ref(),
                kq.group_size,
                kq.bits,
                kq.mode_str,
            );
        }
    }
    load_embedding_affine_or_bf16(
        embed_tokens,
        params,
        "embed_tokens",
        per_layer_quant,
        default_plq,
        FAMILY_NAME,
    )
}

/// Dequantize a quantized tensor (1-D or 2-D, Affine, K-quant RowMajor or Tiled64,
/// MXFP4/MXFP8/NVFP4, FP8 E4M3, Sym8) into `Float32`, or load a dense floating tensor
/// (optionally preserving native `BFloat16` when `preserve_bf16 == true`, otherwise casting
/// to `Float32`).
///
/// Enforces all MLX dequantize invariants:
/// 1. 1-D quantized tensors `expand_dims(0)` before `mlx_dequantize` and `squeeze(0)` after.
/// 2. Affine `scales` and `biases` cast to `Float32` BEFORE `mlx_dequantize` (avoiding F16
///    intermediate arithmetic inside `mlx::core::affine_dequantize`).
/// 3. K-quant `Tiled64` untiles first via `row_major_kquant_arrays`.
/// 4. Dense path rejects orphaned packed `Uint32`/`Int8`/`Uint8` via `ensure_dense_weight_floating`.
pub fn load_dense_or_dequant_tensor(
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    preserve_bf16: bool,
) -> Result<MxArray> {
    if params.contains_key(&format!("{base}.scales")) {
        let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
        if plq.mode == PerLayerMode::Sym8 {
            let w = require_tensor(params, &format!("{base}.weight"))?.astype(DType::Float32)?;
            let mut s =
                require_tensor(params, &format!("{base}.scales"))?.astype(DType::Float32)?;
            if w.ndim()? == 2 && s.ndim()? == 1 {
                s = s.expand_dims(-1)?;
            }
            return w.mul(&s);
        }
        if plq.mode == PerLayerMode::Fp8E4m3 {
            let w_raw = require_tensor(params, &format!("{base}.weight"))?;
            let s_raw = require_tensor(params, &format!("{base}.scales"))?;
            let was_1d = w_raw.ndim()? == 1;
            let mut tmp = HashMap::new();
            tmp.insert(
                format!("{base}.weight"),
                if was_1d { w_raw.expand_dims(0)? } else { w_raw },
            );
            tmp.insert(
                format!("{base}.scales"),
                if was_1d && s_raw.ndim()? == 1 {
                    s_raw.expand_dims(0)?
                } else {
                    s_raw
                },
            );
            let ql = try_build_fp8_e4m3_quantized_linear(&tmp, base)?.ok_or_else(|| {
                Error::from_reason(format!("Inkling2: failed to build fp8_e4m3 for '{base}'"))
            })?;
            let mut out = ql.dequantized_weight()?.astype(DType::Float32)?;
            if was_1d {
                out = out.squeeze(Some(&[0]))?;
            }
            return Ok(out);
        }

        let (mut w, mut s, mut b, mode_str, group_size, bits) = if is_kquant_mode(plq.mode) {
            let Some((w, s, b)) = row_major_kquant_arrays(params, base, plq.mode, plq.layout)?
            else {
                return Err(Error::from_reason(format!(
                    "Inkling2: missing K-quant weight/scales for '{base}' (mode={:?})",
                    plq.mode
                )));
            };
            let s_dtype = s.dtype()?;
            let kq = kquant_mode_params_for_scales(plq.mode, s_dtype).ok_or_else(|| {
                Error::from_reason(format!(
                    "Inkling2: unsupported K-quant scales dtype {s_dtype:?} on '{base}' ({:?})",
                    plq.mode
                ))
            })?;
            (w, s, b, kq.mode_str, kq.group_size, kq.bits)
        } else {
            let w = require_tensor(params, &format!("{base}.weight"))?;
            let s = require_tensor(params, &format!("{base}.scales"))?;
            match plq.mode {
                PerLayerMode::Affine => {
                    // CRITICAL: cast affine scales & biases to Float32 BEFORE mlx_dequantize
                    // because `mlx::core::affine_dequantize` computes `w * s + b` in scales.dtype().
                    let s_f32 = if s.dtype()? == DType::Float32 {
                        s
                    } else {
                        s.astype(DType::Float32)?
                    };
                    let b_f32 = match params.get(&format!("{base}.biases")) {
                        Some(b) => Some(if b.dtype()? == DType::Float32 {
                            b.clone()
                        } else {
                            b.astype(DType::Float32)?
                        }),
                        None => None,
                    };
                    (w, s_f32, b_f32, "affine", plq.group_size, plq.bits)
                }
                PerLayerMode::Mxfp4 => (w, s, None, MXFP4_MODE, MXFP4_GROUP_SIZE, MXFP4_BITS),
                PerLayerMode::Mxfp8 => (w, s, None, MXFP8_MODE, MXFP8_GROUP_SIZE, MXFP8_BITS),
                PerLayerMode::Nvfp4 => (w, s, None, NVFP4_MODE, NVFP4_GROUP_SIZE, NVFP4_BITS),
                other => {
                    return Err(Error::from_reason(format!(
                        "Inkling2: unsupported quantized small-tensor mode {other:?} on '{base}'"
                    )));
                }
            }
        };

        let was_1d = w.ndim()? == 1;
        if was_1d {
            w = w.expand_dims(0)?;
            if s.ndim()? == 1 {
                s = s.expand_dims(0)?;
            }
            if let Some(ref b_arr) = b
                && b_arr.ndim()? == 1
            {
                b = Some(b_arr.expand_dims(0)?);
            }
        }

        let mode_c = CString::new(mode_str)
            .map_err(|e| Error::from_reason(format!("Invalid quant mode '{mode_str}': {e}")))?;
        let biases_ptr = b
            .as_ref()
            .map_or(std::ptr::null_mut(), |arr| arr.as_raw_ptr());
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                w.as_raw_ptr(),
                s.as_raw_ptr(),
                biases_ptr,
                group_size,
                bits,
                DType::Float32 as i32,
                mode_c.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(Error::from_reason(format!(
                "Inkling2: mlx_dequantize failed for '{base}' (mode={mode_str}, gs={group_size}, bits={bits})"
            )));
        }
        let mut out = MxArray::from_handle(handle, "inkling2_small_tensor_dequant")?;
        if was_1d {
            out = out.squeeze(Some(&[0]))?;
        }
        if out.dtype()? != DType::Float32 {
            out = out.astype(DType::Float32)?;
        }
        if plq.mode == PerLayerMode::Nvfp4 {
            if let Some(outer) = resolve_nvfp4_outer_scale_2d(params, base)? {
                out = out.mul(&outer)?;
            }
        } else if let Some(raw_scale) = params.get(&format!("{base}.scale")) {
            let outer = normalize_scalar_outer_scale(raw_scale, &format!("{base}.scale"))?;
            out = out.mul(&outer)?;
        }
        return Ok(out);
    }

    let key = format!("{base}.weight");
    let w = require_tensor(params, &key)?;
    ensure_dense_weight_floating(&key, &w)?;
    let dt = w.dtype()?;
    if (preserve_bf16 && dt == DType::BFloat16) || dt == DType::Float32 {
        Ok(w)
    } else {
        w.astype(DType::Float32)
    }
}

/// Load an Inkling2 2-D linear projection (`self_attn.*` or `lm_head`) and preserve any scalar
/// `{base}.scale` outer scale on non-NVFP4 projections (such as oMLX MXFP4/MXFP8 fused
/// attention splits). NVFP4 projections already resolve `.scale`/`.global_scale`/`.weight_scale_2`/
/// `.weight_global_scale` inside [`load_linear_proj_quantized_or_bf16`]; NVFP4-only outer-scale
/// sidecars on non-NVFP4 projections fail loudly instead of being silently ignored.
pub fn load_inkling2_linear_proj(
    proj: &mut LinearProj,
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<()> {
    load_linear_proj_quantized_or_bf16(
        proj,
        params,
        base,
        per_layer_quant,
        default_plq,
        FAMILY_NAME,
    )?;

    let is_nvfp4_quant = matches!(proj, LinearProj::Quantized(ql) if ql.mode() == NVFP4_MODE);
    if is_nvfp4_quant {
        return Ok(());
    }

    for bad_sfx in [".global_scale", ".weight_scale_2", ".weight_global_scale"] {
        let bad_key = format!("{base}{bad_sfx}");
        if params.contains_key(&bad_key) {
            return Err(Error::from_reason(format!(
                "Inkling2: unsupported NVFP4 outer scale tensor '{bad_key}' on non-NVFP4 projection '{base}'"
            )));
        }
    }

    let scale_key = format!("{base}.scale");
    let Some(raw_scale) = params.get(&scale_key) else {
        return Ok(());
    };
    let outer = normalize_scalar_outer_scale(raw_scale, &scale_key)?;
    match proj {
        LinearProj::Quantized(ql) => {
            if ql.outer_scale().is_none() {
                let placeholder = Linear::new(1, 1, Some(false))?;
                let owned = std::mem::replace(proj, LinearProj::Standard(placeholder));
                if let LinearProj::Quantized(ql_owned) = owned {
                    *proj = LinearProj::Quantized(ql_owned.with_outer_scale(outer));
                }
            }
        }
        LinearProj::Standard(lin) => {
            let w = lin.get_weight();
            let dt = w.dtype()?;
            let w_f32 = if dt == DType::Float32 {
                w
            } else {
                w.astype(DType::Float32)?
            };
            let scaled = w_f32.mul(&outer)?;
            let scaled = if dt == DType::Float32 {
                scaled
            } else {
                scaled.astype(dt)?
            };
            let bias = lin.get_bias();
            *proj = LinearProj::Standard(Linear::from_weights(&scaled, bias.as_ref())?);
        }
        LinearProj::SplashTiled64Q8(_) => {
            return Err(Error::from_reason(format!(
                "Cannot apply outer_scale '{scale_key}' to SplashTiled64Q8 projection"
            )));
        }
    }
    Ok(())
}

pub fn load_dense_or_dequant_f32(
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<MxArray> {
    load_dense_or_dequant_tensor(params, base, per_layer_quant, default_plq, false)
}

pub fn try_load_dense_or_dequant_f32(
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<Option<MxArray>> {
    if params.contains_key(&format!("{base}.weight"))
        || params.contains_key(&format!("{base}.scales"))
    {
        Ok(Some(load_dense_or_dequant_f32(
            params,
            base,
            per_layer_quant,
            default_plq,
        )?))
    } else {
        Ok(None)
    }
}

fn outer_scales_bitwise_compatible(
    a: Option<&MxArray>,
    b: Option<&MxArray>,
) -> Result<Option<Option<MxArray>>> {
    match (a, b) {
        (None, None) => Ok(Some(None)),
        (Some(sa), Some(sb)) => {
            if sa.shape()?.as_ref() != sb.shape()?.as_ref() {
                return Ok(None);
            }
            let va = if sa.dtype()? == DType::Float32 {
                sa.to_float32()?
            } else {
                sa.astype(DType::Float32)?.to_float32()?
            };
            let vb = if sb.dtype()? == DType::Float32 {
                sb.to_float32()?
            } else {
                sb.astype(DType::Float32)?.to_float32()?
            };
            if va.len() == vb.len()
                && va
                    .iter()
                    .zip(vb.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            {
                Ok(Some(Some(sa.clone())))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

fn try_fuse_split_expert_gate_up(gate: &SwitchProj, up: &SwitchProj) -> Result<Option<SwitchProj>> {
    match (gate, up) {
        (SwitchProj::Standard(g), SwitchProj::Standard(u)) => {
            let Some(shared_scale) =
                outer_scales_bitwise_compatible(g.outer_scale(), u.outer_scale())?
            else {
                return Ok(None);
            };
            let gw = g.weight_ref();
            let uw = u.weight_ref();
            let gs = gw.shape()?;
            let us = uw.shape()?;
            if gw.dtype()? != uw.dtype()?
                || gs.len() != 3
                || us.len() != 3
                || gs[0] != us[0]
                || gs[1] != us[1]
                || gs[2] != us[2]
            {
                return Ok(None);
            }
            let w = MxArray::concatenate(gw, uw, 1)?;
            let mut sl = SwitchLinear::from_weight(w);
            if let Some(scale) = shared_scale {
                sl = sl.with_outer_scale(scale);
            }
            Ok(Some(SwitchProj::Standard(sl)))
        }
        (SwitchProj::Quantized(g), SwitchProj::Quantized(u)) => {
            if g.mode() != u.mode()
                || g.bits() != u.bits()
                || g.group_size() != u.group_size()
                || !g.transpose()
                || !u.transpose()
                || crate::models::quant_dispatch::split_kquant_layout(g.mode()).1
                || g.is_symmetric_q8()
                || u.is_symmetric_q8()
                || g.reconstructed_fp8_weight().is_some()
                || u.reconstructed_fp8_weight().is_some()
            {
                return Ok(None);
            }
            let Some(shared_scale) =
                outer_scales_bitwise_compatible(g.outer_scale(), u.outer_scale())?
            else {
                return Ok(None);
            };
            let (gw, uw) = (g.get_weight(), u.get_weight());
            let (gs, us) = (g.get_scales(), u.get_scales());
            if gw.dtype()? != uw.dtype()? || gs.dtype()? != us.dtype()? {
                return Ok(None);
            }
            let (gws, uws) = (gw.shape()?, uw.shape()?);
            let (gss, uss) = (gs.shape()?, us.shape()?);
            if gws.len() != 3
                || uws.len() != 3
                || gss.len() != 3
                || uss.len() != 3
                || gws[0] != uws[0]
                || gws[1] != uws[1]
                || gws[2] != uws[2]
                || gss[0] != uss[0]
                || gss[1] != uss[1]
                || gss[2] != uss[2]
            {
                return Ok(None);
            }
            let biases = match (g.get_biases(), u.get_biases()) {
                (Some(gb), Some(ub)) => {
                    let (gbs, ubs) = (gb.shape()?, ub.shape()?);
                    if gb.dtype()? != ub.dtype()?
                        || gbs.len() != 3
                        || ubs.len() != 3
                        || gbs[0] != ubs[0]
                        || gbs[1] != ubs[1]
                        || gbs[2] != ubs[2]
                    {
                        return Ok(None);
                    }
                    Some(MxArray::concatenate(gb, ub, 1)?)
                }
                (None, None) => None,
                _ => return Ok(None),
            };
            let weight = MxArray::concatenate(gw, uw, 1)?;
            let scales = MxArray::concatenate(gs, us, 1)?;
            let mut qsl = QuantizedSwitchLinear::new(
                weight,
                scales,
                biases,
                g.group_size(),
                g.bits(),
                g.mode().to_string(),
            );
            if let Some(scale) = shared_scale {
                qsl = qsl.with_outer_scale(scale);
            }
            Ok(Some(SwitchProj::Quantized(qsl)))
        }
        _ => Ok(None),
    }
}

/// Load MoE expert `gate_up_proj`, handling both fused `gate_up_proj` and split
/// `gate_proj` + `up_proj` (GGUF `ffn_gate_exps`+`ffn_up_exps` or `mlx-lm`
/// `switch_mlp.{gate,up}_proj`).
///
/// Compatible split pairs are fused along axis 1 BEFORE `try_compact_symmetric_q8_or_promote_bf16()`,
/// and split layers always return `effective_gate_up_interleaved = false`.
pub fn load_expert_gate_up(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    config_gate_up_interleaved: bool,
) -> Result<(ExpertGateUp, bool)> {
    let gu_base = format!("{prefix}.mlp.experts.gate_up_proj");
    if params.contains_key(&format!("{gu_base}.weight"))
        || params.contains_key(&format!("{gu_base}.scales"))
    {
        let mut gu = load_expert_switch_proj(params, &gu_base, per_layer_quant, default_plq)?;
        gu.try_compact_symmetric_q8_or_promote_bf16()?;
        return Ok((ExpertGateUp::Fused(gu), config_gate_up_interleaved));
    }

    let gate_base = format!("{prefix}.mlp.experts.gate_proj");
    let up_base = format!("{prefix}.mlp.experts.up_proj");
    let has_gate = params.contains_key(&format!("{gate_base}.weight"))
        || params.contains_key(&format!("{gate_base}.scales"));
    let has_up = params.contains_key(&format!("{up_base}.weight"))
        || params.contains_key(&format!("{up_base}.scales"));
    if has_gate && has_up {
        let mut gate = load_expert_switch_proj(params, &gate_base, per_layer_quant, default_plq)?;
        let mut up = load_expert_switch_proj(params, &up_base, per_layer_quant, default_plq)?;
        if let Some(mut fused) = try_fuse_split_expert_gate_up(&gate, &up)? {
            fused.try_compact_symmetric_q8_or_promote_bf16()?;
            return Ok((ExpertGateUp::Fused(fused), false));
        }
        gate.try_compact_symmetric_q8_or_promote_bf16()?;
        up.try_compact_symmetric_q8_or_promote_bf16()?;
        return Ok((ExpertGateUp::Split { gate, up }, false));
    }

    Err(Error::from_reason(format!(
        "Inkling2: missing required MoE expert projection '{gu_base}.weight' (or split '{gate_base}.weight' + '{up_base}.weight')"
    )))
}

pub fn load_expert_switch_proj(
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
) -> Result<SwitchProj> {
    if let Some(scales) = params.get(&format!("{base}.scales")) {
        // Native SafeTensors NVFP4 / MXFP8 / MXFP4 checkpoints (`quant_method: "modelopt"` or
        // flat MLX) have no per-layer override, store Uint8 FP8/E8M0 scales, and carry no `.biases`.
        // Match shape ratio FIRST (`* 2` => NVFP4, `* 8` => MXFP8, `* 4` => MXFP4) so neither
        // unscaled NVFP4 nor MXFP8-with-`.scale` falls through to Affine.
        let has_override = per_layer_quant.contains_key(base);
        if !has_override
            && scales.dtype()? == DType::Uint8
            && !params.contains_key(&format!("{base}.biases"))
        {
            let w = require_tensor(params, &format!("{base}.weight"))?;
            let w_shape = w.shape()?;
            let s_shape = scales.shape()?;
            if w.dtype()? == DType::Uint32
                && w_shape.len() == 3
                && s_shape.len() == 3
                && w_shape[0] == s_shape[0]
                && w_shape[1] == s_shape[1]
            {
                let num_experts = w_shape[0];
                if w_shape[2] == s_shape[2] * 2 {
                    // NVFP4: uint32 packed 4-bit (8 elems/u32) + uint8 E4M3 scales (16 elems/scale)
                    let mut q = QuantizedSwitchLinear::new(
                        w,
                        scales.clone(),
                        None,
                        NVFP4_GROUP_SIZE,
                        NVFP4_BITS,
                        NVFP4_MODE.to_string(),
                    );
                    if let Some(outer) = resolve_nvfp4_outer_scale_3d(params, base, num_experts)? {
                        q = q.with_outer_scale(outer);
                    }
                    return Ok(SwitchProj::Quantized(q));
                } else if w_shape[2] == s_shape[2] * 8 {
                    // MXFP8: uint32 packed FP8 E4M3 (4 elems/u32) + uint8 UE8M0 scales (32 elems/scale)
                    let mut q = QuantizedSwitchLinear::new(
                        w,
                        scales.clone(),
                        None,
                        MXFP8_GROUP_SIZE,
                        MXFP8_BITS,
                        MXFP8_MODE.to_string(),
                    );
                    if let Some(outer) = resolve_optional_outer_scale_3d(params, base, num_experts)?
                    {
                        q = q.with_outer_scale(outer);
                    }
                    return Ok(SwitchProj::Quantized(q));
                } else if w_shape[2] == s_shape[2] * 4 {
                    // MXFP4: uint32 packed 4-bit (8 elems/u32) + uint8 UE8M0 scales (32 elems/scale)
                    let mut q = QuantizedSwitchLinear::new(
                        w,
                        scales.clone(),
                        None,
                        MXFP4_GROUP_SIZE,
                        MXFP4_BITS,
                        MXFP4_MODE.to_string(),
                    );
                    if let Some(outer) = resolve_optional_outer_scale_3d(params, base, num_experts)?
                    {
                        q = q.with_outer_scale(outer);
                    }
                    return Ok(SwitchProj::Quantized(q));
                }
            }
        }

        let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
        let qsl = build_qsl(
            params,
            base,
            plq,
            QslBuildSpec {
                family: "Inkling2",
                validate_storage: false,
                fp8: QslFp8Policy::RejectUnsupported,
                sym8: QslSym8Policy::RejectUnsupported,
                nvfp4_only: false,
                affine_optional_outer_scale: true,
                nvfp4_outer_scale: None,
            },
        )?;
        let qsl = qsl.ok_or_else(|| {
            Error::from_reason(format!(
                "Inkling2: failed to build quantized switch linear for '{base}' (mode={:?})",
                plq.mode
            ))
        })?;
        return Ok(SwitchProj::Quantized(qsl));
    }

    let weight_key = format!("{base}.weight");
    let mut w = require_tensor(params, &weight_key)?;
    ensure_dense_weight_floating(&weight_key, &w)?;
    // Normalize non-BF16 dense expert weights (e.g. SafeTensors/unconverted Float16) to BFloat16
    // once at load time: prevents MLX `gather_mm(BF16, F16)` from promoting BOTH operands to
    // Float32 (~4.08 GB/visit) and keeps Stage 2 `inkling2_situ`/`inkling2_moe_combine` compatible.
    if w.dtype()? != DType::BFloat16 {
        w = w.astype(DType::BFloat16)?;
    }
    let num_experts = w.shape_at(0)?;
    let mut sl = SwitchLinear::from_weight(w);
    if let Some(outer) = resolve_optional_outer_scale_3d(params, base, num_experts)? {
        sl = sl.with_outer_scale(outer);
    }
    Ok(SwitchProj::Standard(sl))
}

pub fn build_vision_encoder(
    config: &Inkling2VisionConfig,
    params: &HashMap<String, MxArray>,
    expected_projection_dim: usize,
) -> Result<Inkling2VisionEncoder> {
    if config.projection_dim != expected_projection_dim {
        return Err(Error::from_reason(format!(
            "Inkling2 vision: projection_dim ({}) does not match text hidden_size ({expected_projection_dim})",
            config.projection_dim
        )));
    }
    if config.patch_size == 0
        || config.hidden_size == 0
        || config.num_attention_heads == 0
        || !config
            .hidden_size
            .is_multiple_of(config.num_attention_heads)
        || config.spatial_merge_size == 0
        || config.posemb_grid_size() == 0
    {
        return Err(Error::from_reason(format!(
            "Inkling2 vision: invalid vision config {config:?}"
        )));
    }

    let p = config.patch_size as i64;
    let d = config.hidden_size as i64;
    let m = config.spatial_merge_size as i64;
    let grid = config.posemb_grid_size() as i64;
    let grid_sq = grid * grid;
    let eps = Some(config.layer_norm_eps);

    let require_float = |key: &str| -> Result<MxArray> {
        let t = require_tensor(params, key)?;
        ensure_dense_weight_floating(key, &t)?;
        Ok(t)
    };
    let normalize_vec_d = |t: MxArray, key: &str| -> Result<MxArray> {
        let shape = t.shape()?;
        match shape.as_ref() {
            [dim] if *dim == d => Ok(t),
            [1, dim] if *dim == d => t.squeeze(Some(&[0])),
            other => Err(Error::from_reason(format!(
                "Inkling2 vision: unexpected {key} shape {other:?} (expected [{d}] or [1, {d}])"
            ))),
        }
    };

    let class_embedding = normalize_vec_d(
        require_float("vision_tower.class_embedding")?,
        "vision_tower.class_embedding",
    )?;
    let class_position_embedding = normalize_vec_d(
        require_float("vision_tower.class_position_embedding.weight")?,
        "vision_tower.class_position_embedding.weight",
    )?;

    // GGUF loads `v.patch_embd.weight` as OIHW `[1024, 3, 20, 20]`.
    // Handle OHWI `[1024, 20, 20, 3]` or pre-flattened `[1024, 1200]` cleanly too.
    let patch_raw = require_float("vision_tower.patch_embed.weight")?;
    let p_shape = patch_raw.shape()?;
    let patch_weight_flat = match p_shape.as_ref() {
        [o, 3, ph, pw] if *o == d && *ph == p && *pw == p => patch_raw.reshape(&[d, 3 * p * p])?,
        [o, ph, pw, 3] if *o == d && *ph == p && *pw == p => patch_raw
            .transpose(Some(&[0, 3, 1, 2]))?
            .reshape(&[d, 3 * p * p])?,
        [o, flat] if *o == d && *flat == 3 * p * p => patch_raw,
        other => {
            return Err(Error::from_reason(format!(
                "Inkling2 vision: unexpected patch_embed.weight shape {other:?}"
            )));
        }
    };

    let pos_raw = require_float("vision_tower.position_embedding.weight")?;
    let pos_shape = pos_raw.shape()?;
    let position_embedding = match pos_shape.as_ref() {
        [n, dim] if *n == grid_sq && *dim == d => pos_raw,
        [1, n, dim] if *n == grid_sq && *dim == d => pos_raw.squeeze(Some(&[0]))?,
        [gh, gw, dim] if *gh == grid && *gw == grid && *dim == d => {
            pos_raw.reshape(&[grid_sq, d])?
        }
        other => {
            return Err(Error::from_reason(format!(
                "Inkling2 vision: unexpected position_embedding shape {other:?} (expected [{grid_sq}, {d}], [1, {grid_sq}, {d}], or [{grid}, {grid}, {d}])"
            )));
        }
    };

    let pre_ln = LayerNorm::from_weights(
        &require_float("vision_tower.pre_ln.weight")?,
        Some(&require_float("vision_tower.pre_ln.bias")?),
        eps,
    )?;

    let load_f32_vec = |key: &str| -> Result<MxArray> {
        let t = normalize_vec_d(require_float(key)?, key)?;
        if t.dtype()? == DType::Float32 {
            Ok(t)
        } else {
            t.astype(DType::Float32)
        }
    };
    let load_vision_linear = |base: &str| -> Result<VisionLinear> {
        let w_key = format!("{base}.weight");
        let w = require_float(&w_key)?;
        let b_key = format!("{base}.bias");
        let b = match params.get(&b_key) {
            Some(bias) => {
                ensure_dense_weight_floating(&b_key, bias)?;
                Some(bias)
            }
            None => None,
        };
        VisionLinear::from_weights(&w, b)
    };

    let mut blocks = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let bp = format!("vision_tower.blocks.{i}");
        let norm1 = LayerNorm::from_weights(
            &require_float(&format!("{bp}.norm1.weight"))?,
            Some(&require_float(&format!("{bp}.norm1.bias"))?),
            eps,
        )?;
        let norm2 = LayerNorm::from_weights(
            &require_float(&format!("{bp}.norm2.weight"))?,
            Some(&require_float(&format!("{bp}.norm2.bias"))?),
            eps,
        )?;
        blocks.push(Inkling2VisionBlock {
            norm1,
            q_proj: load_vision_linear(&format!("{bp}.attn.q_proj"))?,
            k_proj: load_vision_linear(&format!("{bp}.attn.k_proj"))?,
            v_proj: load_vision_linear(&format!("{bp}.attn.v_proj"))?,
            o_proj: load_vision_linear(&format!("{bp}.attn.o_proj"))?,
            ls1: load_f32_vec(&format!("{bp}.ls1.weight"))?,
            norm2,
            fc1: load_vision_linear(&format!("{bp}.mlp.fc1"))?,
            fc2: load_vision_linear(&format!("{bp}.mlp.fc2"))?,
            ls2: load_f32_vec(&format!("{bp}.ls2.weight"))?,
        });
    }

    let proj_fc1 = load_vision_linear("vision_projector.fc1")?;
    let proj_fc2 = load_vision_linear("vision_projector.fc2")?;
    let merged_dim = m * m * d;
    let fc1_shape = proj_fc1.linear.get_weight().shape()?;
    if fc1_shape.len() != 2 || fc1_shape[1] != merged_dim {
        return Err(Error::from_reason(format!(
            "Inkling2 vision: vision_projector.fc1.weight shape {:?} incompatible with merged dim {merged_dim}",
            fc1_shape.as_ref()
        )));
    }
    let fc2_shape = proj_fc2.linear.get_weight().shape()?;
    if fc2_shape.len() != 2
        || fc2_shape[0] != expected_projection_dim as i64
        || fc2_shape[1] != fc1_shape[0]
    {
        return Err(Error::from_reason(format!(
            "Inkling2 vision: vision_projector.fc2.weight shape {:?} incompatible with fc1 out {} and projection_dim {expected_projection_dim}",
            fc2_shape.as_ref(),
            fc1_shape[0]
        )));
    }

    Ok(Inkling2VisionEncoder {
        config: config.clone(),
        class_embedding,
        class_position_embedding,
        patch_weight_flat,
        position_embedding,
        pre_ln,
        blocks,
        proj_fc1,
        proj_fc2,
    })
}

fn require_tensor(params: &HashMap<String, MxArray>, key: &str) -> Result<MxArray> {
    params
        .get(key)
        .cloned()
        .ok_or_else(|| Error::from_reason(format!("Inkling2: missing required tensor '{key}'")))
}

/// Detected SafeTensors checkpoint naming layout (probed on raw keys BEFORE prefix stripping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inkling2CheckpointLayout {
    /// Native Thinking Machines HF SafeTensors (`model.llm.embed.weight`, interleaved `w13`).
    Release,
    /// oMLX converted SafeTensors (`model.embed.weight`, fused `attn.in_proj`, interleaved `w13`).
    OMlx,
    /// mlx-vlm converted SafeTensors (`model.language_model.embed_tokens.weight`, interleaved `gate_up_proj`).
    MlxVlm,
    /// mlx-lm converted SafeTensors (`language_model.model.embed_tokens.weight`, split `switch_mlp.{gate,up}_proj`).
    MlxLm,
    /// GGUF or already-canonical Inkling2 layout.
    Canonical,
}

const ST_QUANT_SUFFIXES: [&str; 8] = [
    ".weight",
    ".scales",
    ".weight_scale",
    ".biases",
    ".scale",
    ".global_scale",
    ".weight_scale_2",
    ".weight_global_scale",
];

fn split_st_quant_suffix(key: &str) -> Option<(&str, &'static str)> {
    for suffix in ST_QUANT_SUFFIXES {
        if let Some(base) = key.strip_suffix(suffix) {
            return Some((base, suffix));
        }
    }
    None
}

fn canonical_st_quant_suffix(suffix: &'static str) -> &'static str {
    if suffix == ".weight_scale" {
        ".scales"
    } else {
        suffix
    }
}

fn is_scalar_outer_scale_suffix(suffix: &str) -> bool {
    matches!(
        suffix,
        ".scale" | ".global_scale" | ".weight_scale_2" | ".weight_global_scale"
    )
}

fn maybe_view_u8_to_u32(tensor: MxArray) -> Result<MxArray> {
    if tensor.dtype()? == DType::Uint8 {
        tensor.view(DType::Uint32)
    } else {
        Ok(tensor)
    }
}

fn expand_global_loop_msg_queries(
    out: &mut HashMap<String, MxArray>,
    tensor: MxArray,
    config: &Inkling2Config,
    key: &str,
) -> Result<()> {
    let lc = config.loop_config.as_ref().ok_or_else(|| {
        Error::from_reason(format!(
            "Inkling2 ST: unexpected top-level loop query '{key}' on model without loop_config"
        ))
    })?;
    let expected_core = lc.core_end.saturating_sub(lc.core_start) as i64;
    let d = config.hidden_size as i64;
    let shape = tensor.shape()?;
    if shape.as_ref() != [expected_core, 4, d] {
        return Err(Error::from_reason(format!(
            "Inkling2 ST: top-level loop query '{key}' has shape {:?}, expected [{expected_core}, 4, {d}]",
            shape.as_ref()
        )));
    }
    for ci in 0..expected_core {
        let q = tensor
            .slice(&[ci, 0, 0], &[ci + 1, 4, d])?
            .squeeze(Some(&[0]))?;
        // Deterministic precedence: per-layer `layers.{L}.loop_msg_query.weight` wins if already present.
        out.entry(format!(
            "layers.{}.loop_msg_query.weight",
            lc.core_start + ci as usize
        ))
        .or_insert(q);
    }
    Ok(())
}

fn normalize_sconv_weight(tensor: MxArray, key: &str) -> Result<MxArray> {
    match tensor.ndim()? {
        2 => Ok(tensor),
        3 => {
            let shape = tensor.shape()?;
            if shape[1] == 1 {
                tensor.squeeze(Some(&[1]))
            } else if shape[2] == 1 {
                tensor.squeeze(Some(&[2]))
            } else {
                Err(Error::from_reason(format!(
                    "Inkling2 ST: unexpected 3-D sconv weight shape {:?} for '{key}' (expected [C, 1, K] or [C, K, 1])",
                    shape.as_ref()
                )))
            }
        }
        other => Err(Error::from_reason(format!(
            "Inkling2 ST: unexpected {other}-D sconv weight for '{key}'"
        ))),
    }
}

fn normalize_dynamic_static_conv(tensor: MxArray, rev_k: &MxArray) -> Result<MxArray> {
    tensor.transpose(None)?.take(rev_k, 1)
}

pub fn detect_inkling2_safetensors_layout(
    raw: &HashMap<String, MxArray>,
) -> Inkling2CheckpointLayout {
    if raw.contains_key("model.llm.embed.weight")
        || raw.contains_key("model.llm.embed.scales")
        || raw.contains_key("llm.embed.weight")
        || raw.contains_key("llm.embed.scales")
        || raw.contains_key("model.llm.layers.0.attn.wq_du.weight")
        || raw.contains_key("llm.layers.0.attn.wq_du.weight")
    {
        return Inkling2CheckpointLayout::Release;
    }
    if raw.contains_key("model.embed.weight")
        || raw.contains_key("model.embed.scales")
        || raw.contains_key("embed.weight")
        || raw.contains_key("embed.scales")
        || raw.keys().any(|k| {
            k.contains(".attn.in_proj.")
                || k.ends_with(".mlp.router_weight")
                || k.contains(".mlp.experts.w13.")
                || k.ends_with(".loop_down")
        })
    {
        return Inkling2CheckpointLayout::OMlx;
    }
    // Check `MlxVlm`-exclusive structural markers BEFORE `MlxLm`-exclusive markers so a
    // partially converted `mlx-vlm` checkpoint with both fused and split layers is still
    // detected as `MlxVlm` (preserving interleaved order for its fused layers while split
    // layers force non-interleaved per-layer inside `load_expert_gate_up`).
    if raw.keys().any(|k| {
        k.contains(".post_attention_convolution.")
            || k.contains(".post_mlp_convolution.")
            || k.ends_with(".self_attn.q_l2_clip.scale")
            || k.contains(".self_attn.rel_logits_proj.proj")
    }) {
        return Inkling2CheckpointLayout::MlxVlm;
    }
    if raw.keys().any(|k| {
        k.contains(".mlp.switch_mlp.")
            || k.ends_with(".mlp.gate_weight")
            || k.ends_with(".self_attn.q_scale")
            || k.contains(".attn_sconv.conv.")
    }) {
        return Inkling2CheckpointLayout::MlxLm;
    }
    // Shared `mlx-vlm` / `mlx-lm` markers: disambiguate by wrapper prefix when present.
    if raw.keys().any(|k| {
        k.contains(".q_message_gate.")
            || k.ends_with(".attention_input.query")
            || k.contains(".self_attn.r_proj.")
    }) {
        if raw.keys().any(|k| {
            k.starts_with("language_model.model.") || k.starts_with("language_model.lm_head.")
        }) {
            return Inkling2CheckpointLayout::MlxLm;
        }
        return Inkling2CheckpointLayout::MlxVlm;
    }
    // Recognize canonical tensor names BEFORE wrapper-only fallbacks so an already-canonical
    // checkpoint nested under `language_model.model.*` keeps `Canonical` and preserves explicit
    // `config.gate_up_interleaved`.
    if raw.keys().any(|k| {
        k.contains(".self_attn.k_conv.")
            || k.contains(".self_attn.v_conv.")
            || k.contains(".self_attn.post_conv.")
            || k.contains(".mlp.post_conv.")
            || k.contains(".loop_ctrl.")
            || k.contains(".attn_res_query.")
            || k.contains(".ffn_res_query.")
            || k.contains(".loop_msg_query.")
            || k.contains(".self_attn.q_clip.")
            || k.contains(".self_attn.rel_bias.")
    }) {
        return Inkling2CheckpointLayout::Canonical;
    }
    if raw
        .keys()
        .any(|k| k.starts_with("language_model.model.") || k.starts_with("language_model.lm_head."))
    {
        return Inkling2CheckpointLayout::MlxLm;
    }
    if raw.keys().any(|k| k.starts_with("model.language_model.")) {
        return Inkling2CheckpointLayout::MlxVlm;
    }
    Inkling2CheckpointLayout::Canonical
}

pub fn strip_inkling2_wrapper_prefixes(
    raw_params: HashMap<String, MxArray>,
) -> HashMap<String, MxArray> {
    let mut params = HashMap::with_capacity(raw_params.len());
    for (k, v) in raw_params {
        let norm_key = if let Some(rest) = k.strip_prefix("model.language_model.model.") {
            rest.to_owned()
        } else if let Some(rest) = k.strip_prefix("model.language_model.") {
            rest.to_owned()
        } else if let Some(rest) = k.strip_prefix("language_model.model.") {
            rest.to_owned()
        } else if let Some(rest) = k.strip_prefix("language_model.") {
            rest.to_owned()
        } else if let Some(rest) = k.strip_prefix("model.") {
            rest.to_owned()
        } else {
            k
        };
        params.insert(norm_key, v);
    }
    params
}

fn slice_fused_projection_group(
    out: &mut HashMap<String, MxArray>,
    lp: &str,
    suffix: &str,
    tensor: MxArray,
    segments: &[(&str, i64)],
    source_key: &str,
) -> Result<()> {
    if is_scalar_outer_scale_suffix(suffix) && tensor.size()? == 1 {
        for &(target_proj, _) in segments {
            out.insert(
                format!("{lp}.self_attn.{target_proj}{suffix}"),
                tensor.clone(),
            );
        }
        return Ok(());
    }
    let total_expected: i64 = segments.iter().map(|(_, rows)| *rows).sum();
    let total_rows = tensor.shape_at(0)?;
    if total_rows != total_expected {
        return Err(Error::from_reason(format!(
            "Inkling2 oMLX: fused projection '{source_key}' has {total_rows} rows, expected {total_expected}"
        )));
    }
    let mut offset = 0i64;
    for &(target_proj, rows) in segments {
        let sliced = tensor.slice_axis(0, offset, offset + rows)?;
        out.insert(format!("{lp}.self_attn.{target_proj}{suffix}"), sliced);
        offset += rows;
    }
    Ok(())
}

/// Shape-derived normalization metadata returned by [`normalize_inkling2_safetensors_params`]
/// so [`remap_inkling2_per_layer_quant`] follows the exact same oMLX split plan as the tensors.
#[derive(Default, Debug, Clone)]
pub struct Inkling2StNormResult {
    pub gate_up_interleaved: Option<bool>,
    pub omlx_fused_in_proj: HashSet<usize>,
    pub omlx_fused_q: HashSet<usize>,
    pub omlx_fused_k: HashSet<usize>,
    pub omlx_fused_v: HashSet<usize>,
}

/// Normalize SafeTensors text layouts (`Release`, `oMLX`, `mlx-vlm`, `mlx-lm`) into the
/// canonical internal Inkling2 namespace used by `load_weights_sync`.
pub fn normalize_inkling2_safetensors_params(
    params: &mut HashMap<String, MxArray>,
    layout: Inkling2CheckpointLayout,
    config: &Inkling2Config,
) -> Result<Inkling2StNormResult> {
    if layout == Inkling2CheckpointLayout::Canonical {
        // Even when per-layer tensors are already canonical, expand a top-level
        // `[C, 4, D]` loop message query tensor if present (per-layer queries take precedence).
        for top_key in [
            "message_input.query",
            "message_queries",
            "loop_message.query",
        ] {
            if let Some(tensor) = params.remove(top_key) {
                expand_global_loop_msg_queries(params, tensor, config, top_key)?;
            }
        }
        return Ok(Inkling2StNormResult::default());
    }

    let raw = std::mem::take(params);
    let mut out: HashMap<String, MxArray> = HashMap::with_capacity(raw.len());

    let d = config.hidden_size as i64;
    let n_heads = config.num_attention_heads as i64;
    let n_kv = config.num_key_value_heads as i64;
    let head_dim = config.head_dim as i64;
    let d_rel = config.d_rel as i64;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let rel_dim = n_heads * d_rel;
    let taps = n_kv * config.sconv_kernel_size as i64;
    let gate_rank = config
        .loop_config
        .as_ref()
        .map_or(64i64, |lc| lc.gate_rank as i64);

    let k_len = config.sconv_kernel_size as i32;
    let rev_vals: Vec<i32> = (0..k_len).rev().collect();
    let rev_k = MxArray::from_int32(&rev_vals, &[k_len as i64])?;

    // Release layout pairs `weight_amax` and `weight_outer_scale_denominator` per `(layer, proj)`.
    let mut expert_amax: HashMap<(usize, &'static str), MxArray> = HashMap::new();
    let mut expert_denom: HashMap<(usize, &'static str), MxArray> = HashMap::new();

    // Pre-scan which raw prefixes carry a quantization scale companion (`.scales` / `.weight_scale` /
    // Release `*_weight_scale`) so packed Uint8 ModelOpt weights are reinterpreted as Uint32 ONLY
    // when paired with scales (leaving orphaned Uint8 dense weights caught by `ensure_dense_weight_floating`).
    let mut bases_with_scales: HashSet<String> = HashSet::new();
    for k in raw.keys() {
        if let Some(base) = k
            .strip_suffix(".scales")
            .or_else(|| k.strip_suffix(".weight_scale"))
        {
            bases_with_scales.insert(base.to_string());
        } else if let Some(base) = k.strip_suffix("_weight_scale") {
            bases_with_scales.insert(format!("{base}_weight"));
        }
    }

    // Pre-scan oMLX fused projection shapes so `.scales`/`.biases`/`.global_scale` and
    // `per_layer_quant` overrides fan out consistently from the exact same split plan.
    let mut omlx_fused_in_proj: HashSet<usize> = HashSet::new();
    let mut omlx_fused_q: HashSet<usize> = HashSet::new();
    let mut omlx_fused_k: HashSet<usize> = HashSet::new();
    let mut omlx_fused_v: HashSet<usize> = HashSet::new();
    if layout == Inkling2CheckpointLayout::OMlx {
        let full_q_rows = 2 * q_dim + rel_dim + n_heads;
        let full_kv_rows = kv_dim + taps;
        for (key, tensor) in &raw {
            if let Some(rest) = key.strip_prefix("layers.")
                && let Some((layer_str, suffix)) = rest.split_once('.')
                && let Ok(layer_idx) = layer_str.parse::<usize>()
            {
                if suffix == "attn.in_proj.weight" {
                    omlx_fused_in_proj.insert(layer_idx);
                } else if suffix == "attn.q_proj.weight"
                    && tensor.shape_at(0).ok() == Some(full_q_rows)
                {
                    omlx_fused_q.insert(layer_idx);
                } else if suffix == "attn.k_proj.weight"
                    && tensor.shape_at(0).ok() == Some(full_kv_rows)
                {
                    omlx_fused_k.insert(layer_idx);
                } else if suffix == "attn.v_proj.weight"
                    && tensor.shape_at(0).ok() == Some(full_kv_rows)
                {
                    omlx_fused_v.insert(layer_idx);
                }
            }
        }
    }

    for (key, tensor) in raw {
        // Leave vision keys untouched for `normalize_inkling2_vision_params`.
        if key.starts_with("visual.")
            || key.starts_with("vision_tower.")
            || key.starts_with("vision_projector.")
        {
            out.insert(key, tensor);
            continue;
        }

        match layout {
            Inkling2CheckpointLayout::Release => {
                // 1. Top-level Release LLM weights
                if let Some((base, q_sfx)) = split_st_quant_suffix(&key) {
                    let dst_base = match base {
                        "llm.embed" => Some("embed_tokens"),
                        "llm.embed_norm" => Some("embed_norm"),
                        "llm.norm" => Some("norm"),
                        "llm.unembed" => Some("lm_head"),
                        _ => None,
                    };
                    if let Some(dst) = dst_base {
                        let out_sfx = canonical_st_quant_suffix(q_sfx);
                        let t = if q_sfx == ".weight" && bases_with_scales.contains(base) {
                            maybe_view_u8_to_u32(tensor)?
                        } else {
                            tensor
                        };
                        out.insert(format!("{dst}{out_sfx}"), t);
                        continue;
                    }
                }
                match key.as_str() {
                    "llm.attn_res.output_query" => {
                        out.insert("output_res_query.weight".to_string(), tensor);
                        continue;
                    }
                    "llm.middle_cycle_cross_pass_queries" => {
                        out.insert("loop_res_query.weight".to_string(), tensor);
                        continue;
                    }
                    "llm.middle_cycle_cross_pass_kv_queries" => {
                        out.insert("loop_kv_res_query.weight".to_string(), tensor);
                        continue;
                    }
                    _ => {}
                }

                // 2. AttnRes queries (`attn_queries.{idx}` -> physical layer `idx + 1`)
                if let Some(rest) = key.strip_prefix("llm.attn_res.attn_queries.") {
                    let idx: usize = rest.parse().map_err(|e| {
                        Error::from_reason(format!(
                            "Inkling2 ST: invalid attn_queries index '{rest}': {e}"
                        ))
                    })?;
                    out.insert(format!("layers.{}.attn_res_query.weight", idx + 1), tensor);
                    continue;
                }
                if let Some(rest) = key.strip_prefix("llm.attn_res.mlp_queries.") {
                    let idx: usize = rest.parse().map_err(|e| {
                        Error::from_reason(format!(
                            "Inkling2 ST: invalid mlp_queries index '{rest}': {e}"
                        ))
                    })?;
                    out.insert(format!("layers.{idx}.ffn_res_query.weight"), tensor);
                    continue;
                }

                // 3. Per-layer Release weights (`llm.layers.{L}.*`)
                if let Some(rest) = key.strip_prefix("llm.layers.")
                    && let Some((layer_str, suffix)) = rest.split_once('.')
                {
                    let layer_idx: usize = layer_str.parse().map_err(|e| {
                        Error::from_reason(format!(
                            "Inkling2 ST: invalid layer index '{layer_str}': {e}"
                        ))
                    })?;
                    let lp = format!("layers.{layer_idx}");
                    match suffix {
                        "attn.q_l2_clip.scale" => {
                            out.insert(format!("{lp}.self_attn.q_clip.weight"), tensor);
                        }
                        "attn.rel_l2_clip.scale" => {
                            out.insert(format!("{lp}.self_attn.rel_clip.weight"), tensor);
                        }
                        "attn.rel_logits_proj.proj" => {
                            out.insert(format!("{lp}.self_attn.rel_bias.weight"), tensor);
                        }
                        "attn.k_sconv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.k_conv.weight"), w);
                        }
                        "attn.v_sconv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.v_conv.weight"), w);
                        }
                        "attn_sconv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.post_conv.weight"), w);
                        }
                        "mlp_sconv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.mlp.post_conv.weight"), w);
                        }
                        "attn.k_sconv.static_w" => {
                            let w = normalize_dynamic_static_conv(tensor, &rev_k)?;
                            out.insert(format!("{lp}.self_attn.k_conv.weight"), w);
                        }
                        "attn.v_sconv.static_w" => {
                            let w = normalize_dynamic_static_conv(tensor, &rev_k)?;
                            out.insert(format!("{lp}.self_attn.v_conv.weight"), w);
                        }
                        "attn.k_sconv.weight_proj" => {
                            out.insert(format!("{lp}.self_attn.k_conv_proj.weight"), tensor);
                        }
                        "attn.v_sconv.weight_proj" => {
                            out.insert(format!("{lp}.self_attn.v_conv_proj.weight"), tensor);
                        }
                        "mlp.gate.bias" => {
                            out.insert(format!("{lp}.mlp.gate.e_score_correction_bias"), tensor);
                        }
                        "mlp.experts.w13_weight" => {
                            let w = if bases_with_scales.contains(&key) {
                                maybe_view_u8_to_u32(tensor)?
                            } else {
                                tensor
                            };
                            out.insert(format!("{lp}.mlp.experts.gate_up_proj.weight"), w);
                        }
                        "mlp.experts.w13_weight_scale" => {
                            out.insert(format!("{lp}.mlp.experts.gate_up_proj.scales"), tensor);
                        }
                        "mlp.experts.w13_weight_amax" => {
                            expert_amax.insert((layer_idx, "gate_up_proj"), tensor);
                        }
                        "mlp.experts.w13_weight_outer_scale_denominator" => {
                            expert_denom.insert((layer_idx, "gate_up_proj"), tensor);
                        }
                        "mlp.experts.w2_weight" => {
                            let w = if bases_with_scales.contains(&key) {
                                maybe_view_u8_to_u32(tensor)?
                            } else {
                                tensor
                            };
                            out.insert(format!("{lp}.mlp.experts.down_proj.weight"), w);
                        }
                        "mlp.experts.w2_weight_scale" => {
                            out.insert(format!("{lp}.mlp.experts.down_proj.scales"), tensor);
                        }
                        "mlp.experts.w2_weight_amax" => {
                            expert_amax.insert((layer_idx, "down_proj"), tensor);
                        }
                        "mlp.experts.w2_weight_outer_scale_denominator" => {
                            expert_denom.insert((layer_idx, "down_proj"), tensor);
                        }
                        _ if suffix.starts_with("controllers.") => {
                            if let Some(ctrl_rest) = suffix.strip_prefix("controllers.")
                                && let Some((stream_raw, proj_raw)) = ctrl_rest.split_once('.')
                            {
                                let stream = match stream_raw {
                                    "attn" => "q",
                                    "k" => "k",
                                    "v" => "v",
                                    "mlp" => "mlp",
                                    other => {
                                        return Err(Error::from_reason(format!(
                                            "Inkling2 ST: unknown controller stream '{other}' in '{key}'"
                                        )));
                                    }
                                };
                                let proj = match proj_raw {
                                    "down_weight" => "down_proj.weight",
                                    "gain_weight" => "gain_proj.weight",
                                    "forget_weight" => "forget_proj.weight",
                                    other => {
                                        return Err(Error::from_reason(format!(
                                            "Inkling2 ST: unknown controller weight '{other}' in '{key}'"
                                        )));
                                    }
                                };
                                out.insert(format!("{lp}.loop_ctrl.{stream}.{proj}"), tensor);
                            } else {
                                out.insert(key, tensor);
                            }
                        }
                        _ => {
                            if let Some((base, q_sfx)) = split_st_quant_suffix(suffix) {
                                let mapped = match base {
                                    "attn_norm" => Some("input_layernorm"),
                                    "q_input_norm" => Some("self_attn.q_inp_norm"),
                                    "k_input_norm" => Some("self_attn.k_inp_norm"),
                                    "v_input_norm" => Some("self_attn.v_inp_norm"),
                                    "mlp_norm" => Some("post_attention_layernorm"),
                                    "attn.wq_du" => Some("self_attn.q_proj"),
                                    "attn.wk_dv" => Some("self_attn.k_proj"),
                                    "attn.wv_dv" => Some("self_attn.v_proj"),
                                    "attn.wr_du" => Some("self_attn.rel_proj"),
                                    "attn.gate_attn" => Some("self_attn.gate_proj"),
                                    "attn.attn_sink_proj" => Some("self_attn.sink_proj"),
                                    "attn.wo_ud" => Some("self_attn.o_proj"),
                                    "attn.k_sconv.weight_proj" => Some("self_attn.k_conv_proj"),
                                    "attn.v_sconv.weight_proj" => Some("self_attn.v_conv_proj"),
                                    "mlp.gate" => Some("mlp.gate"),
                                    _ => None,
                                };
                                if let Some(dst) = mapped {
                                    let raw_base = key.strip_suffix(q_sfx).unwrap_or(&key);
                                    let out_sfx = canonical_st_quant_suffix(q_sfx);
                                    let t = if q_sfx == ".weight"
                                        && bases_with_scales.contains(raw_base)
                                    {
                                        maybe_view_u8_to_u32(tensor)?
                                    } else {
                                        tensor
                                    };
                                    out.insert(format!("{lp}.{dst}{out_sfx}"), t);
                                    continue;
                                }
                            }
                            out.insert(key, tensor);
                        }
                    }
                    continue;
                }
                out.insert(key, tensor);
            }

            Inkling2CheckpointLayout::OMlx => {
                // 1. Top-level oMLX weights
                if let Some((base, q_sfx)) = split_st_quant_suffix(&key) {
                    match base {
                        "embed" | "embed_tokens" => {
                            out.insert(format!("embed_tokens{q_sfx}"), tensor);
                            continue;
                        }
                        "unembed" | "lm_head" => {
                            out.insert(format!("lm_head{q_sfx}"), tensor);
                            continue;
                        }
                        "embed_norm" => {
                            out.insert(format!("embed_norm{q_sfx}"), tensor);
                            continue;
                        }
                        "norm" => {
                            out.insert(format!("norm{q_sfx}"), tensor);
                            continue;
                        }
                        _ => {}
                    }
                }
                match key.as_str() {
                    "final_input.query" | "attn_res.output_query" => {
                        out.insert("output_res_query.weight".to_string(), tensor);
                        continue;
                    }
                    "message_queries" | "message_input.query" | "loop_message.query" => {
                        expand_global_loop_msg_queries(&mut out, tensor, config, &key)?;
                        continue;
                    }
                    _ => {}
                }

                // 2. Per-layer oMLX weights (`layers.{L}.*`)
                if let Some(rest) = key.strip_prefix("layers.")
                    && let Some((layer_str, suffix)) = rest.split_once('.')
                {
                    let layer_idx: usize = layer_str.parse().map_err(|e| {
                        Error::from_reason(format!(
                            "Inkling2 oMLX: invalid layer index '{layer_str}': {e}"
                        ))
                    })?;
                    let lp = format!("layers.{layer_idx}");

                    // Bare (non-quant-suffixed) exact names first so `attn.rel_proj` never collides.
                    match suffix {
                        "attn.q_scale" => {
                            out.insert(format!("{lp}.self_attn.q_clip.weight"), tensor);
                            continue;
                        }
                        "attn.r_scale" | "attn.rel_scale" => {
                            out.insert(format!("{lp}.self_attn.rel_clip.weight"), tensor);
                            continue;
                        }
                        "attn.rel_proj" => {
                            out.insert(format!("{lp}.self_attn.rel_bias.weight"), tensor);
                            continue;
                        }
                        "attn.k_conv" | "attn.k_conv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.k_conv.weight"), w);
                            continue;
                        }
                        "attn.v_conv" | "attn.v_conv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.v_conv.weight"), w);
                            continue;
                        }
                        "attn.k_static" | "attn.k_static.weight" => {
                            let w = normalize_dynamic_static_conv(tensor, &rev_k)?;
                            out.insert(format!("{lp}.self_attn.k_conv.weight"), w);
                            continue;
                        }
                        "attn.v_static" | "attn.v_static.weight" => {
                            let w = normalize_dynamic_static_conv(tensor, &rev_k)?;
                            out.insert(format!("{lp}.self_attn.v_conv.weight"), w);
                            continue;
                        }
                        "attn_conv" | "attn_conv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.post_conv.weight"), w);
                            continue;
                        }
                        "mlp_conv" | "mlp_conv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.mlp.post_conv.weight"), w);
                            continue;
                        }
                        "attn_input.query" | "attention_input.query" => {
                            out.insert(format!("{lp}.attn_res_query.weight"), tensor);
                            continue;
                        }
                        "mlp_input.query" => {
                            out.insert(format!("{lp}.ffn_res_query.weight"), tensor);
                            continue;
                        }
                        "mlp.router_weight" => {
                            out.insert(format!("{lp}.mlp.gate.weight"), tensor);
                            continue;
                        }
                        "mlp.router_bias" | "mlp.gate.bias" => {
                            out.insert(format!("{lp}.mlp.gate.e_score_correction_bias"), tensor);
                            continue;
                        }
                        "loop_message.query" | "message_input.query" => {
                            out.insert(format!("{lp}.loop_msg_query.weight"), tensor);
                            continue;
                        }
                        "loop_down" | "loop_down.weight" => {
                            // Packed `[4, 2*D, rank]` -> per-stream `[rank, 2*D]`.
                            let reshaped = tensor.reshape(&[4, 2 * d, gate_rank])?;
                            for (g, stream) in [(0i64, "q"), (1, "k"), (2, "v"), (3, "mlp")] {
                                let w = reshaped
                                    .slice(&[g, 0, 0], &[g + 1, 2 * d, gate_rank])?
                                    .squeeze(Some(&[0]))?
                                    .transpose(None)?;
                                out.insert(format!("{lp}.loop_ctrl.{stream}.down_proj.weight"), w);
                            }
                            continue;
                        }
                        "loop_gain_forget" | "loop_gain_forget.weight" => {
                            // Packed `[4, rank, 2*D]` -> cols `[0..D]` gain^T, cols `[D..2*D]` forget^T.
                            let reshaped = tensor.reshape(&[4, gate_rank, 2 * d])?;
                            for (g, stream) in [(0i64, "q"), (1, "k"), (2, "v"), (3, "mlp")] {
                                let gf = reshaped
                                    .slice(&[g, 0, 0], &[g + 1, gate_rank, 2 * d])?
                                    .squeeze(Some(&[0]))?;
                                let gain = gf.slice(&[0, 0], &[gate_rank, d])?.transpose(None)?;
                                let forget =
                                    gf.slice(&[0, d], &[gate_rank, 2 * d])?.transpose(None)?;
                                out.insert(
                                    format!("{lp}.loop_ctrl.{stream}.gain_proj.weight"),
                                    gain,
                                );
                                out.insert(
                                    format!("{lp}.loop_ctrl.{stream}.forget_proj.weight"),
                                    forget,
                                );
                            }
                            continue;
                        }
                        _ => {}
                    }

                    if let Some((base, q_sfx)) = split_st_quant_suffix(suffix) {
                        let raw_base = key.strip_suffix(q_sfx).unwrap_or(&key);
                        let out_sfx = canonical_st_quant_suffix(q_sfx);
                        match base {
                            "attn.in_proj" => {
                                let t =
                                    if q_sfx == ".weight" && bases_with_scales.contains(raw_base) {
                                        maybe_view_u8_to_u32(tensor)?
                                    } else {
                                        tensor
                                    };
                                slice_fused_projection_group(
                                    &mut out,
                                    &lp,
                                    out_sfx,
                                    t,
                                    &[
                                        ("q_proj", q_dim),
                                        ("k_proj", kv_dim),
                                        ("v_proj", kv_dim),
                                        ("rel_proj", rel_dim),
                                        ("gate_proj", q_dim),
                                        ("sink_proj", n_heads),
                                    ],
                                    &key,
                                )?;
                                continue;
                            }
                            "attn.q_proj" if omlx_fused_q.contains(&layer_idx) => {
                                let t =
                                    if q_sfx == ".weight" && bases_with_scales.contains(raw_base) {
                                        maybe_view_u8_to_u32(tensor)?
                                    } else {
                                        tensor
                                    };
                                slice_fused_projection_group(
                                    &mut out,
                                    &lp,
                                    out_sfx,
                                    t,
                                    &[
                                        ("q_proj", q_dim),
                                        ("rel_proj", rel_dim),
                                        ("gate_proj", q_dim),
                                        ("sink_proj", n_heads),
                                    ],
                                    &key,
                                )?;
                                continue;
                            }
                            "attn.k_proj" if omlx_fused_k.contains(&layer_idx) => {
                                let t =
                                    if q_sfx == ".weight" && bases_with_scales.contains(raw_base) {
                                        maybe_view_u8_to_u32(tensor)?
                                    } else {
                                        tensor
                                    };
                                slice_fused_projection_group(
                                    &mut out,
                                    &lp,
                                    out_sfx,
                                    t,
                                    &[("k_proj", kv_dim), ("k_conv_proj", taps)],
                                    &key,
                                )?;
                                continue;
                            }
                            "attn.v_proj" if omlx_fused_v.contains(&layer_idx) => {
                                let t =
                                    if q_sfx == ".weight" && bases_with_scales.contains(raw_base) {
                                        maybe_view_u8_to_u32(tensor)?
                                    } else {
                                        tensor
                                    };
                                slice_fused_projection_group(
                                    &mut out,
                                    &lp,
                                    out_sfx,
                                    t,
                                    &[("v_proj", kv_dim), ("v_conv_proj", taps)],
                                    &key,
                                )?;
                                continue;
                            }
                            "mlp.experts.w13" => {
                                let raw_base = key.strip_suffix(q_sfx).unwrap_or(&key);
                                let out_sfx = canonical_st_quant_suffix(q_sfx);
                                let t =
                                    if q_sfx == ".weight" && bases_with_scales.contains(raw_base) {
                                        maybe_view_u8_to_u32(tensor)?
                                    } else {
                                        tensor
                                    };
                                out.insert(format!("{lp}.mlp.experts.gate_up_proj{out_sfx}"), t);
                                continue;
                            }
                            "mlp.experts.w2" => {
                                let raw_base = key.strip_suffix(q_sfx).unwrap_or(&key);
                                let out_sfx = canonical_st_quant_suffix(q_sfx);
                                let t =
                                    if q_sfx == ".weight" && bases_with_scales.contains(raw_base) {
                                        maybe_view_u8_to_u32(tensor)?
                                    } else {
                                        tensor
                                    };
                                out.insert(format!("{lp}.mlp.experts.down_proj{out_sfx}"), t);
                                continue;
                            }
                            _ => {
                                let mapped = match base {
                                    "attn_norm" | "input_layernorm" => Some("input_layernorm"),
                                    "q_input_norm"
                                    | "q_input_layernorm"
                                    | "attn.q_input_norm"
                                    | "self_attn.q_inp_norm" => Some("self_attn.q_inp_norm"),
                                    "k_input_norm"
                                    | "k_input_layernorm"
                                    | "attn.k_input_norm"
                                    | "self_attn.k_inp_norm" => Some("self_attn.k_inp_norm"),
                                    "v_input_norm"
                                    | "v_input_layernorm"
                                    | "attn.v_input_norm"
                                    | "self_attn.v_inp_norm" => Some("self_attn.v_inp_norm"),
                                    "mlp_norm" | "post_attention_layernorm" => {
                                        Some("post_attention_layernorm")
                                    }
                                    "attn.q_proj" => Some("self_attn.q_proj"),
                                    "attn.k_proj" => Some("self_attn.k_proj"),
                                    "attn.v_proj" => Some("self_attn.v_proj"),
                                    "attn.r_proj" => Some("self_attn.rel_proj"),
                                    "attn.gate_proj" => Some("self_attn.gate_proj"),
                                    "attn.sink_proj" => Some("self_attn.sink_proj"),
                                    "attn.o_proj" => Some("self_attn.o_proj"),
                                    "mlp.router" | "mlp.gate" => Some("mlp.gate"),
                                    _ => None,
                                };
                                if let Some(dst) = mapped {
                                    let raw_base = key.strip_suffix(q_sfx).unwrap_or(&key);
                                    let out_sfx = canonical_st_quant_suffix(q_sfx);
                                    let t = if q_sfx == ".weight"
                                        && bases_with_scales.contains(raw_base)
                                    {
                                        maybe_view_u8_to_u32(tensor)?
                                    } else {
                                        tensor
                                    };
                                    out.insert(format!("{lp}.{dst}{out_sfx}"), t);
                                    continue;
                                }
                            }
                        }
                    }
                    out.insert(key, tensor);
                    continue;
                }
                out.insert(key, tensor);
            }

            Inkling2CheckpointLayout::MlxVlm | Inkling2CheckpointLayout::MlxLm => {
                // 1. Top-level mlx-vlm / mlx-lm weights
                match key.as_str() {
                    "final_input.query" | "attn_res.output_query" => {
                        out.insert("output_res_query.weight".to_string(), tensor);
                        continue;
                    }
                    "message_queries" | "message_input.query" | "loop_message.query" => {
                        expand_global_loop_msg_queries(&mut out, tensor, config, &key)?;
                        continue;
                    }
                    _ => {}
                }

                // 2. Per-layer mlx-vlm / mlx-lm weights (`layers.{L}.*`)
                if let Some(rest) = key.strip_prefix("layers.")
                    && let Some((layer_str, suffix)) = rest.split_once('.')
                {
                    let layer_idx: usize = layer_str.parse().map_err(|e| {
                        Error::from_reason(format!(
                            "Inkling2 MLX: invalid layer index '{layer_str}': {e}"
                        ))
                    })?;
                    let lp = format!("layers.{layer_idx}");

                    // Bare / exact keys first (guards `self_attn.rel_proj` vs `self_attn.rel_proj.*` collision!)
                    match suffix {
                        "self_attn.rel_proj" | "self_attn.rel_logits_proj.proj" => {
                            out.insert(format!("{lp}.self_attn.rel_bias.weight"), tensor);
                            continue;
                        }
                        "self_attn.q_scale" | "self_attn.q_l2_clip.scale" => {
                            out.insert(format!("{lp}.self_attn.q_clip.weight"), tensor);
                            continue;
                        }
                        "self_attn.rel_scale"
                        | "self_attn.r_scale"
                        | "self_attn.rel_l2_clip.scale" => {
                            out.insert(format!("{lp}.self_attn.rel_clip.weight"), tensor);
                            continue;
                        }
                        "self_attn.k_sconv.conv1d.weight"
                        | "self_attn.k_sconv.conv.weight"
                        | "self_attn.k_sconv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.k_conv.weight"), w);
                            continue;
                        }
                        "self_attn.v_sconv.conv1d.weight"
                        | "self_attn.v_sconv.conv.weight"
                        | "self_attn.v_sconv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.v_conv.weight"), w);
                            continue;
                        }
                        "self_attn.k_sconv.static_weight" | "self_attn.k_sconv.static_w" => {
                            let w = normalize_dynamic_static_conv(tensor, &rev_k)?;
                            out.insert(format!("{lp}.self_attn.k_conv.weight"), w);
                            continue;
                        }
                        "self_attn.v_sconv.static_weight" | "self_attn.v_sconv.static_w" => {
                            let w = normalize_dynamic_static_conv(tensor, &rev_k)?;
                            out.insert(format!("{lp}.self_attn.v_conv.weight"), w);
                            continue;
                        }
                        "self_attn.k_sconv.weight_proj" => {
                            out.insert(format!("{lp}.self_attn.k_conv_proj.weight"), tensor);
                            continue;
                        }
                        "self_attn.v_sconv.weight_proj" => {
                            out.insert(format!("{lp}.self_attn.v_conv_proj.weight"), tensor);
                            continue;
                        }
                        "post_attention_convolution.conv1d.weight"
                        | "attn_sconv.conv.weight"
                        | "attn_sconv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.self_attn.post_conv.weight"), w);
                            continue;
                        }
                        "post_mlp_convolution.conv1d.weight"
                        | "mlp_sconv.conv.weight"
                        | "mlp_sconv.weight" => {
                            let w = normalize_sconv_weight(tensor, &key)?;
                            out.insert(format!("{lp}.mlp.post_conv.weight"), w);
                            continue;
                        }
                        "attention_input.query" | "attn_input.query" => {
                            out.insert(format!("{lp}.attn_res_query.weight"), tensor);
                            continue;
                        }
                        "mlp_input.query" => {
                            out.insert(format!("{lp}.ffn_res_query.weight"), tensor);
                            continue;
                        }
                        "message_input.query" => {
                            out.insert(format!("{lp}.loop_msg_query.weight"), tensor);
                            continue;
                        }
                        "mlp.gate_weight" => {
                            out.insert(format!("{lp}.mlp.gate.weight"), tensor);
                            continue;
                        }
                        "mlp.e_score_correction_bias"
                        | "mlp.gate.e_score_correction_bias"
                        | "mlp.gate.bias" => {
                            out.insert(format!("{lp}.mlp.gate.e_score_correction_bias"), tensor);
                            continue;
                        }
                        _ if suffix.starts_with("controllers.") => {
                            if let Some(ctrl_rest) = suffix.strip_prefix("controllers.")
                                && let Some((stream_raw, proj_raw)) = ctrl_rest.split_once('.')
                            {
                                let stream = match stream_raw {
                                    "attn" => "q",
                                    "k" => "k",
                                    "v" => "v",
                                    "mlp" => "mlp",
                                    other => {
                                        return Err(Error::from_reason(format!(
                                            "Inkling2 MLX: unknown controller stream '{other}' in '{key}'"
                                        )));
                                    }
                                };
                                let proj = match proj_raw {
                                    "down_weight" => "down_proj.weight",
                                    "gain_weight" => "gain_proj.weight",
                                    "forget_weight" => "forget_proj.weight",
                                    other => {
                                        return Err(Error::from_reason(format!(
                                            "Inkling2 MLX: unknown controller weight '{other}' in '{key}'"
                                        )));
                                    }
                                };
                                out.insert(format!("{lp}.loop_ctrl.{stream}.{proj}"), tensor);
                                continue;
                            }
                        }
                        _ => {}
                    }

                    if let Some((base, q_sfx)) = split_st_quant_suffix(suffix) {
                        // Message gate projections (`{q,k,v,mlp}_message_gate.*`)
                        if let Some((gate_prefix, gate_proj)) = base.split_once("_message_gate.")
                            && matches!(gate_prefix, "q" | "k" | "v" | "mlp")
                        {
                            let mapped_proj = match gate_proj {
                                "down_proj" => Some("down_proj"),
                                "message_gate_proj" => Some("gain_proj"),
                                "forget_gate_proj" => Some("forget_proj"),
                                _ => None,
                            };
                            if let Some(p) = mapped_proj {
                                out.insert(
                                    format!("{lp}.loop_ctrl.{gate_prefix}.{p}{q_sfx}"),
                                    tensor,
                                );
                                continue;
                            }
                        }

                        // Experts (`mlp.experts.{gate_up_proj,down_proj}` or `mlp.switch_mlp.{gate,up,down}_proj`)
                        let expert_dst = match base {
                            "mlp.experts.gate_up_proj" => Some("mlp.experts.gate_up_proj"),
                            "mlp.experts.down_proj" | "mlp.switch_mlp.down_proj" => {
                                Some("mlp.experts.down_proj")
                            }
                            "mlp.switch_mlp.gate_proj" => Some("mlp.experts.gate_proj"),
                            "mlp.switch_mlp.up_proj" => Some("mlp.experts.up_proj"),
                            _ => None,
                        };
                        if let Some(dst) = expert_dst {
                            let raw_base = key.strip_suffix(q_sfx).unwrap_or(&key);
                            let out_sfx = canonical_st_quant_suffix(q_sfx);
                            let t = if q_sfx == ".weight" && bases_with_scales.contains(raw_base) {
                                maybe_view_u8_to_u32(tensor)?
                            } else {
                                tensor
                            };
                            out.insert(format!("{lp}.{dst}{out_sfx}"), t);
                            continue;
                        }

                        // Norms & attention projections
                        let mapped = match base {
                            "q_input_layernorm"
                            | "q_input_norm"
                            | "self_attn.q_input_layernorm"
                            | "self_attn.q_inp_norm" => Some("self_attn.q_inp_norm"),
                            "k_input_layernorm"
                            | "k_input_norm"
                            | "self_attn.k_input_layernorm"
                            | "self_attn.k_inp_norm" => Some("self_attn.k_inp_norm"),
                            "v_input_layernorm"
                            | "v_input_norm"
                            | "self_attn.v_input_layernorm"
                            | "self_attn.v_inp_norm" => Some("self_attn.v_inp_norm"),
                            "self_attn.r_proj" => Some("self_attn.rel_proj"),
                            "self_attn.k_sconv.weight_proj" => Some("self_attn.k_conv_proj"),
                            "self_attn.v_sconv.weight_proj" => Some("self_attn.v_conv_proj"),
                            _ => None,
                        };
                        if let Some(dst) = mapped {
                            let raw_base = key.strip_suffix(q_sfx).unwrap_or(&key);
                            let out_sfx = canonical_st_quant_suffix(q_sfx);
                            let t = if q_sfx == ".weight" && bases_with_scales.contains(raw_base) {
                                maybe_view_u8_to_u32(tensor)?
                            } else {
                                tensor
                            };
                            out.insert(format!("{lp}.{dst}{out_sfx}"), t);
                            continue;
                        }
                    }

                    out.insert(key, tensor);
                    continue;
                }

                out.insert(key, tensor);
            }

            Inkling2CheckpointLayout::Canonical => unreachable!(),
        }
    }

    // Materialize per-expert Release NVFP4 `outer_scale = amax / outer_scale_denominator` (`[E]` F32).
    for ((layer_idx, proj_name), amax) in expert_amax {
        let denom = expert_denom.remove(&(layer_idx, proj_name)).ok_or_else(|| {
            Error::from_reason(format!(
                "Inkling2 ST: missing outer_scale_denominator for layers.{layer_idx}.mlp.experts.{proj_name}"
            ))
        })?;
        let outer = amax
            .astype(DType::Float32)?
            .div(&denom.astype(DType::Float32)?)?;
        out.insert(
            format!("layers.{layer_idx}.mlp.experts.{proj_name}.scale"),
            outer,
        );
    }
    if let Some(((layer_idx, proj_name), _)) = expert_denom.into_iter().next() {
        return Err(Error::from_reason(format!(
            "Inkling2 ST: orphaned outer_scale_denominator without matching weight_amax for layers.{layer_idx}.mlp.experts.{proj_name}"
        )));
    }

    let has_split_experts = out.keys().any(|k| {
        k.ends_with(".mlp.experts.gate_proj.weight") || k.ends_with(".mlp.experts.gate_proj.scales")
    });
    let has_fused_experts = out.keys().any(|k| {
        k.ends_with(".mlp.experts.gate_up_proj.weight")
            || k.ends_with(".mlp.experts.gate_up_proj.scales")
    });
    *params = out;
    let gate_up_interleaved = match layout {
        Inkling2CheckpointLayout::Release | Inkling2CheckpointLayout::OMlx => Some(true),
        Inkling2CheckpointLayout::MlxVlm => {
            // Preserve interleaved order for any stored fused layers; split layers always
            // force `effective_gate_up_interleaved = false` per-layer inside `load_expert_gate_up`.
            if has_fused_experts {
                Some(true)
            } else if has_split_experts {
                Some(false)
            } else {
                None
            }
        }
        Inkling2CheckpointLayout::MlxLm => {
            // Only force non-interleaved when all layers are split; if fused layers coexist,
            // leave `config.gate_up_interleaved` untouched while split layers force `false` per-layer.
            if has_split_experts && !has_fused_experts {
                Some(false)
            } else {
                None
            }
        }
        Inkling2CheckpointLayout::Canonical => None,
    };
    Ok(Inkling2StNormResult {
        gate_up_interleaved,
        omlx_fused_in_proj,
        omlx_fused_q,
        omlx_fused_k,
        omlx_fused_v,
    })
}

/// Infer 2-D NVFP4 / MXFP8 / MXFP4 per-layer overrides from validated storage geometry
/// (`Uint32` `.weight` + `Uint8` `.scales` + no `.biases`) for checkpoints whose config carries
/// no MLX `quantization` entries (e.g. Release ModelOpt NVFP4 SafeTensors).
pub fn infer_unregistered_2d_fp_quant_overrides(
    params: &HashMap<String, MxArray>,
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
) -> Result<()> {
    for (key, scales) in params {
        let Some(base) = key.strip_suffix(".scales") else {
            continue;
        };
        let norm_key = crate::models::quant_dispatch::normalize_per_layer_key(base);
        if per_layer_quant.contains_key(base) || per_layer_quant.contains_key(&norm_key) {
            continue;
        }
        if scales.dtype()? != DType::Uint8 || params.contains_key(&format!("{base}.biases")) {
            continue;
        }
        let Some(w) = params.get(&format!("{base}.weight")) else {
            continue;
        };
        if w.dtype()? != DType::Uint32 {
            continue;
        }
        let w_shape = w.shape()?;
        let s_shape = scales.shape()?;
        if w_shape.len() != 2 || s_shape.len() != 2 || w_shape[0] != s_shape[0] {
            continue;
        }
        let inferred = if w_shape[1] == s_shape[1] * 2 {
            Some(PerLayerQuant {
                bits: NVFP4_BITS,
                group_size: NVFP4_GROUP_SIZE,
                mode: PerLayerMode::Nvfp4,
                layout: Default::default(),
                input_amax: None,
            })
        } else if w_shape[1] == s_shape[1] * 8 {
            Some(PerLayerQuant {
                bits: MXFP8_BITS,
                group_size: MXFP8_GROUP_SIZE,
                mode: PerLayerMode::Mxfp8,
                layout: Default::default(),
                input_amax: None,
            })
        } else if w_shape[1] == s_shape[1] * 4 {
            Some(PerLayerQuant {
                bits: MXFP4_BITS,
                group_size: MXFP4_GROUP_SIZE,
                mode: PerLayerMode::Mxfp4,
                layout: Default::default(),
                input_amax: None,
            })
        } else {
            None
        };
        if let Some(plq) = inferred {
            per_layer_quant.insert(norm_key, plq);
        }
    }
    Ok(())
}

/// Normalize SafeTensors vision tower keys independently of text layout across all 4
/// verified Inkling2 SafeTensors layouts (matching Splash `InklingVision.cpp:139-186`):
/// 1. Transformers / MLX (`model.vision_tower.*` -> `vision_tower.*` + `merger.linear_{1,2}`)
/// 2. Release HF (`model.visual.backbone.*` -> `visual.backbone.*` + `visual.proj_{in,out}`)
/// 3. oMLX (`vision_tower.backbone.*` + `vision_tower.proj_{in,out}`)
/// 4. thoddnn NVFP4 (`vision_tower.*` + `vision_tower.proj_{in,out}`)
///
/// Transposes 2-D flattened HWC `embeddings.patch_embedding.weight` (`[D, P*P*3]`) to CHW once
/// (leaving 4-D OIHW/OHWI or already-canonical `vision_tower.patch_embed.weight` untouched),
/// and rejects quantized vision weights (`.scales` / `.weight_scale`) so `load_weights_sync`
/// cleanly falls back to text-only mode.
pub fn normalize_inkling2_vision_params(
    params: &mut HashMap<String, MxArray>,
    config: &Inkling2Config,
) -> Result<()> {
    // Reject quantized vision weights before any remap so fallback engages cleanly.
    if let Some(qkey) = params.keys().find(|k| {
        (k.starts_with("visual.")
            || k.starts_with("vision_tower.")
            || k.starts_with("vision_projector."))
            && (k.ends_with(".scales") || k.ends_with(".weight_scale"))
    }) {
        return Err(Error::from_reason(format!(
            "vision tower is quantized (found '{qkey}'); quantized vision weights are not supported"
        )));
    }

    // Probe the 4 SafeTensors vision layouts after `strip_inkling2_wrapper_prefixes`:
    // `(owner_prefix, backbone_prefix)`.
    let detected = if params.contains_key("visual.backbone.embeddings.patch_embedding.weight") {
        // Layout 2: Release HF (`model.visual.backbone.*` + `model.visual.proj_{in,out}.*`)
        Some(("visual.", "visual.backbone."))
    } else if params.contains_key("vision_tower.backbone.embeddings.patch_embedding.weight") {
        // Layout 3: oMLX (`vision_tower.backbone.*` + `vision_tower.proj_{in,out}.*`)
        Some(("vision_tower.", "vision_tower.backbone."))
    } else if params.contains_key("vision_tower.embeddings.patch_embedding.weight") {
        // Layout 1 (Transformers / MLX: `vision_tower.*` + `vision_tower.merger.linear_{1,2}.*`)
        // & Layout 4 (thoddnn NVFP4: `vision_tower.*` + `vision_tower.proj_{in,out}.*`)
        Some(("vision_tower.", "vision_tower."))
    } else {
        None
    };

    let Some((owner_prefix, backbone_prefix)) = detected else {
        return Ok(());
    };

    let vision_patch = config
        .vision_config
        .as_ref()
        .map_or(20i64, |v| v.patch_size as i64);

    let keys_to_move: Vec<String> = params
        .keys()
        .filter(|k| k.starts_with(owner_prefix))
        .cloned()
        .collect();
    let mut moved: Vec<(String, MxArray)> = Vec::with_capacity(keys_to_move.len());
    for key in keys_to_move {
        if let Some(tensor) = params.remove(&key) {
            moved.push((key, tensor));
        }
    }

    for (key, tensor) in moved {
        // 1. Backbone tensors (`{backbone_prefix}*`)
        if let Some(brest) = key.strip_prefix(backbone_prefix) {
            match brest {
                "embeddings.class_embedding" => {
                    params.insert("vision_tower.class_embedding".to_string(), tensor);
                    continue;
                }
                "embeddings.cls_position_embedding" => {
                    params.insert(
                        "vision_tower.class_position_embedding.weight".to_string(),
                        tensor,
                    );
                    continue;
                }
                "embeddings.position_embedding" | "embeddings.position_embedding.weight" => {
                    params.insert("vision_tower.position_embedding.weight".to_string(), tensor);
                    continue;
                }
                "embeddings.patch_embedding.weight" => {
                    // All 4 SafeTensors layouts store 2-D `[D, P*P*3]` in HWC `(P, P, 3)` order;
                    // `Inkling2VisionEncoder` expects CHW `(3, P, P)` flattened `[D, 3*P*P]`.
                    // 4-D OIHW/OHWI weights are left untouched for `build_vision_encoder`.
                    let shape = tensor.shape()?;
                    let converted =
                        if shape.len() == 2 && shape[1] == 3 * vision_patch * vision_patch {
                            let d_vis = shape[0];
                            tensor
                                .reshape(&[d_vis, vision_patch, vision_patch, 3])?
                                .transpose(Some(&[0, 3, 1, 2]))?
                                .reshape(&[d_vis, 3 * vision_patch * vision_patch])?
                        } else {
                            tensor
                        };
                    params.insert("vision_tower.patch_embed.weight".to_string(), converted);
                    continue;
                }
                "ln_pre.weight" | "pre_layernorm.weight" => {
                    params.insert("vision_tower.pre_ln.weight".to_string(), tensor);
                    continue;
                }
                "ln_pre.bias" | "pre_layernorm.bias" => {
                    params.insert("vision_tower.pre_ln.bias".to_string(), tensor);
                    continue;
                }
                _ if brest.starts_with("layers.") => {
                    if let Some(lrest) = brest.strip_prefix("layers.")
                        && let Some((blk_str, sub)) = lrest.split_once('.')
                    {
                        let bp = format!("vision_tower.blocks.{blk_str}");
                        let mapped = match sub {
                            "ln_1.weight" | "layernorm_before.weight" => Some("norm1.weight"),
                            "ln_1.bias" | "layernorm_before.bias" => Some("norm1.bias"),
                            "ln_2.weight" | "layernorm_after.weight" => Some("norm2.weight"),
                            "ln_2.bias" | "layernorm_after.bias" => Some("norm2.bias"),
                            "ls_1.gamma" | "lambda_1" | "lambda_1.weight" => Some("ls1.weight"),
                            "ls_2.gamma" | "lambda_2" | "lambda_2.weight" => Some("ls2.weight"),
                            "self_attn.q_proj.weight" => Some("attn.q_proj.weight"),
                            "self_attn.q_proj.bias" => Some("attn.q_proj.bias"),
                            "self_attn.k_proj.weight" => Some("attn.k_proj.weight"),
                            "self_attn.k_proj.bias" => Some("attn.k_proj.bias"),
                            "self_attn.v_proj.weight" => Some("attn.v_proj.weight"),
                            "self_attn.v_proj.bias" => Some("attn.v_proj.bias"),
                            "self_attn.out_proj.weight" => Some("attn.o_proj.weight"),
                            "self_attn.out_proj.bias" => Some("attn.o_proj.bias"),
                            "mlp.c_fc.weight" | "mlp.fc1.weight" => Some("mlp.fc1.weight"),
                            "mlp.c_fc.bias" | "mlp.fc1.bias" => Some("mlp.fc1.bias"),
                            "mlp.c_proj.weight" | "mlp.fc2.weight" => Some("mlp.fc2.weight"),
                            "mlp.c_proj.bias" | "mlp.fc2.bias" => Some("mlp.fc2.bias"),
                            _ => None,
                        };
                        if let Some(m) = mapped {
                            params.insert(format!("{bp}.{m}"), tensor);
                            continue;
                        }
                    }
                }
                _ => {}
            }
        }

        // 2. Projector tensors (`{owner_prefix}proj_{in,out}.*` or `{owner_prefix}merger.linear_{1,2}.*`)
        if let Some(orest) = key.strip_prefix(owner_prefix) {
            let proj_dst = match orest {
                "proj_in.weight" | "merger.linear_1.weight" => Some("vision_projector.fc1.weight"),
                "proj_in.bias" | "merger.linear_1.bias" => Some("vision_projector.fc1.bias"),
                "proj_out.weight" | "merger.linear_2.weight" => Some("vision_projector.fc2.weight"),
                "proj_out.bias" | "merger.linear_2.bias" => Some("vision_projector.fc2.bias"),
                _ => None,
            };
            if let Some(dst) = proj_dst {
                params.insert(dst.to_string(), tensor);
                continue;
            }
        }

        params.insert(key, tensor);
    }
    Ok(())
}

/// Remap converter-specific `per_layer_quant` keys into the canonical Inkling2 namespace,
/// fanning out oMLX fused `attn.in_proj` / `attn.{q,k,v}_proj` overrides using the exact
/// shape-derived split plan from `norm`.
pub fn remap_inkling2_per_layer_quant(
    per_layer_quant: &mut HashMap<String, PerLayerQuant>,
    layout: Inkling2CheckpointLayout,
    norm: &Inkling2StNormResult,
    config: &Inkling2Config,
) -> Result<()> {
    if per_layer_quant.is_empty() || layout == Inkling2CheckpointLayout::Canonical {
        return Ok(());
    }
    let n_phys = config.num_physical_layers();
    let old = std::mem::take(per_layer_quant);
    let mut remapped: HashMap<String, PerLayerQuant> = HashMap::with_capacity(old.len() * 2);

    for (raw_key, plq) in old {
        // Preserve already-normalized key as fallback, then add canonical target(s).
        let stripped = raw_key
            .strip_prefix("language_model.")
            .or_else(|| raw_key.strip_prefix("llm."))
            .unwrap_or(&raw_key);

        match stripped {
            "embed" => {
                remapped.insert("embed_tokens".to_string(), plq);
                continue;
            }
            "unembed" => {
                remapped.insert("lm_head".to_string(), plq);
                continue;
            }
            _ => {}
        }

        if let Some(rest) = stripped.strip_prefix("layers.")
            && let Some((layer_str, sub)) = rest.split_once('.')
            && let Ok(layer_idx) = layer_str.parse::<usize>()
        {
            if layer_idx >= n_phys {
                return Err(Error::from_reason(format!(
                    "Inkling2: quantization override '{raw_key}' references out-of-range physical layer {layer_idx} (num_physical_layers={n_phys})"
                )));
            }
            let lp = format!("layers.{layer_idx}");
            match sub {
                // oMLX fused attention projections -> fan out using exact shape-derived split plan
                "attn.in_proj"
                    if layout == Inkling2CheckpointLayout::OMlx
                        && norm.omlx_fused_in_proj.contains(&layer_idx) =>
                {
                    for dst in [
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.rel_proj",
                        "self_attn.gate_proj",
                        "self_attn.sink_proj",
                    ] {
                        remapped.entry(format!("{lp}.{dst}")).or_insert(plq);
                    }
                    continue;
                }
                // Ignore stale `attn.in_proj` metadata when no fused `attn.in_proj` tensor exists
                // so independent projections retain their own overrides / file-wide defaults.
                "attn.in_proj" => {
                    continue;
                }
                "attn.q_proj"
                    if layout == Inkling2CheckpointLayout::OMlx
                        && norm.omlx_fused_q.contains(&layer_idx) =>
                {
                    for dst in [
                        "self_attn.q_proj",
                        "self_attn.rel_proj",
                        "self_attn.gate_proj",
                        "self_attn.sink_proj",
                    ] {
                        remapped.entry(format!("{lp}.{dst}")).or_insert(plq);
                    }
                    continue;
                }
                "attn.k_proj"
                    if layout == Inkling2CheckpointLayout::OMlx
                        && norm.omlx_fused_k.contains(&layer_idx) =>
                {
                    for dst in ["self_attn.k_proj", "self_attn.k_conv_proj"] {
                        remapped.entry(format!("{lp}.{dst}")).or_insert(plq);
                    }
                    continue;
                }
                "attn.v_proj"
                    if layout == Inkling2CheckpointLayout::OMlx
                        && norm.omlx_fused_v.contains(&layer_idx) =>
                {
                    for dst in ["self_attn.v_proj", "self_attn.v_conv_proj"] {
                        remapped.entry(format!("{lp}.{dst}")).or_insert(plq);
                    }
                    continue;
                }
                // Release / oMLX / mlx-vlm / mlx-lm single-target aliases (including renamed norms!)
                "attn_norm" => {
                    remapped.insert(format!("{lp}.input_layernorm"), plq);
                    continue;
                }
                "mlp_norm" => {
                    remapped.insert(format!("{lp}.post_attention_layernorm"), plq);
                    continue;
                }
                "q_input_norm"
                | "q_input_layernorm"
                | "attn.q_input_norm"
                | "self_attn.q_input_layernorm" => {
                    remapped.insert(format!("{lp}.self_attn.q_inp_norm"), plq);
                    continue;
                }
                "k_input_norm"
                | "k_input_layernorm"
                | "attn.k_input_norm"
                | "self_attn.k_input_layernorm" => {
                    remapped.insert(format!("{lp}.self_attn.k_inp_norm"), plq);
                    continue;
                }
                "v_input_norm"
                | "v_input_layernorm"
                | "attn.v_input_norm"
                | "self_attn.v_input_layernorm" => {
                    remapped.insert(format!("{lp}.self_attn.v_inp_norm"), plq);
                    continue;
                }
                "attn.wq_du" | "attn.q_proj" => {
                    remapped.insert(format!("{lp}.self_attn.q_proj"), plq);
                    continue;
                }
                "attn.wk_dv" | "attn.k_proj" => {
                    remapped.insert(format!("{lp}.self_attn.k_proj"), plq);
                    continue;
                }
                "attn.wv_dv" | "attn.v_proj" => {
                    remapped.insert(format!("{lp}.self_attn.v_proj"), plq);
                    continue;
                }
                "attn.wr_du" | "attn.r_proj" | "self_attn.r_proj" => {
                    remapped.insert(format!("{lp}.self_attn.rel_proj"), plq);
                    continue;
                }
                "attn.gate_attn" | "attn.gate_proj" => {
                    remapped.insert(format!("{lp}.self_attn.gate_proj"), plq);
                    continue;
                }
                "attn.attn_sink_proj" | "attn.sink_proj" => {
                    remapped.insert(format!("{lp}.self_attn.sink_proj"), plq);
                    continue;
                }
                "attn.wo_ud" | "attn.o_proj" => {
                    remapped.insert(format!("{lp}.self_attn.o_proj"), plq);
                    continue;
                }
                "attn.k_sconv.weight_proj" | "self_attn.k_sconv.weight_proj" => {
                    remapped.insert(format!("{lp}.self_attn.k_conv_proj"), plq);
                    continue;
                }
                "attn.v_sconv.weight_proj" | "self_attn.v_sconv.weight_proj" => {
                    remapped.insert(format!("{lp}.self_attn.v_conv_proj"), plq);
                    continue;
                }
                "mlp.router" => {
                    remapped.insert(format!("{lp}.mlp.gate"), plq);
                    continue;
                }
                "mlp.experts.w13" => {
                    remapped.insert(format!("{lp}.mlp.experts.gate_up_proj"), plq);
                    continue;
                }
                "mlp.experts.w2" | "mlp.switch_mlp.down_proj" => {
                    remapped.insert(format!("{lp}.mlp.experts.down_proj"), plq);
                    continue;
                }
                "mlp.switch_mlp.gate_proj" => {
                    remapped.insert(format!("{lp}.mlp.experts.gate_proj"), plq);
                    continue;
                }
                "mlp.switch_mlp.up_proj" => {
                    remapped.insert(format!("{lp}.mlp.experts.up_proj"), plq);
                    continue;
                }
                _ => {
                    if let Some((gate_prefix, gate_proj)) = sub.split_once("_message_gate.")
                        && matches!(gate_prefix, "q" | "k" | "v" | "mlp")
                    {
                        let mapped_proj = match gate_proj {
                            "down_proj" => Some("down_proj"),
                            "message_gate_proj" => Some("gain_proj"),
                            "forget_gate_proj" => Some("forget_proj"),
                            _ => None,
                        };
                        if let Some(p) = mapped_proj {
                            remapped.insert(format!("{lp}.loop_ctrl.{gate_prefix}.{p}"), plq);
                            continue;
                        }
                    }
                }
            }
        }

        remapped.insert(stripped.to_string(), plq);
    }

    *per_layer_quant = remapped;
    Ok(())
}

#[cfg(test)]
mod batch1_cuda_tests {
    use super::*;
    use crate::engine::warmup::Step;

    #[test]
    fn cuda_warmup_plan_covers_scalar_prefill_moe_bucket_tree_and_varlen_verify() {
        let plan = inkling2_cuda_warmup_plan_for(4, INKLING2_CUDA_WARMUP_SLICE_ROWS, true, Some(8));
        assert_eq!(plan.lanes, 4);
        assert_eq!(plan.slice_rows, 64);
        assert!(plan.steps.contains(&Step::Class(2)));
        assert!(plan.steps.contains(&Step::Class(16)));
        assert!(plan.steps.contains(&Step::Speculative {
            width: 1,
            drafts: 8,
        }));
        assert!(plan.steps.contains(&Step::Speculative {
            width: 1,
            drafts: 4,
        }));
        assert!(plan.steps.contains(&Step::Speculative {
            width: 2,
            drafts: 4,
        }));
    }

    #[test]
    fn planned_ram_state_cap_scales_on_large_ram_and_keeps_small_floor() {
        let state_bytes = 87 * 1024 * 1024; // ~87 MiB
        // Low-headroom host keeps lane_floor (4 * 4 = 16).
        assert_eq!(planned_ram_state_cap(4, 6 * (1 << 30), state_bytes), 16);
        // 128 GiB host (~90 GiB dynamic budget) scales past 96 up to 128 cap.
        let large_cap = planned_ram_state_cap(4, 90 * (1 << 30), state_bytes);
        assert!(large_cap >= 100 && large_cap <= 128, "got {large_cap}");
        assert_eq!(planned_ram_state_cap(4, 200 * (1 << 30), state_bytes), 128);
    }

    #[test]
    fn load_warmup_mode_skips_precompile_and_scheduler_warmup_when_env_set() {
        assert!(parse_skip_warmup_env(Some("1")));
        assert!(parse_skip_warmup_env(Some(" true ")));
        assert!(parse_skip_warmup_env(Some("YES")));
        assert!(!parse_skip_warmup_env(Some("0")));
        assert!(!parse_skip_warmup_env(Some("false")));
        assert!(!parse_skip_warmup_env(None));

        // MLX_SKIP_WARMUP=1 skips both CUDA long-context precompile and
        // scheduler warmup even when scheduler cache and CUDA ops are available.
        let skip = parse_skip_warmup_env(Some("1"));
        assert_eq!(
            select_load_warmup_mode(false, true, true, false, skip),
            LoadWarmupMode::Skip
        );
        assert_eq!(
            select_load_warmup_mode(true, true, false, false, skip),
            LoadWarmupMode::Skip
        );

        // Without MLX_SKIP_WARMUP, live CUDA runs both precompile and warmup plan,
        // Metal runs Metal warmup, and unavailable cache skips warmup.
        let run = parse_skip_warmup_env(None);
        assert_eq!(
            select_load_warmup_mode(false, true, true, false, run),
            LoadWarmupMode::CudaPlan {
                precompile_long_ctx: true,
            }
        );
        assert_eq!(
            select_load_warmup_mode(false, true, true, true, run),
            LoadWarmupMode::CudaPlan {
                precompile_long_ctx: false,
            }
        );
        assert_eq!(
            select_load_warmup_mode(false, true, false, false, run),
            LoadWarmupMode::CudaPlan {
                precompile_long_ctx: false,
            }
        );
        assert_eq!(
            select_load_warmup_mode(true, true, false, false, run),
            LoadWarmupMode::Metal
        );
        assert_eq!(
            select_load_warmup_mode(false, false, true, false, run),
            LoadWarmupMode::Skip
        );
    }
}
