use crate::array::attention::{scaled_dot_product_attention, scaled_dot_product_attention_causal};
use crate::array::{DType, MxArray};
use crate::engine::decode_tuning::gpu_core_count;
use crate::inference_trace::{
    elapsed_ms, enabled as inference_trace_enabled, write as write_inference_trace,
};
use crate::nn::{Linear, RMSNorm, RoPE, rms_norm_unscaled};
use crate::transformer::paged_kv_cache_adapter::{
    PagedDecodeRouteHint, PagedKVCacheAdapter, PagedRaggedRow, SeqId,
};
use crate::transformer::paged_policy::{
    LivePrefillHeadroom, estimate_paged_pool_sdpa_bytes, estimate_varlen_paged_attention_bytes,
    live_headroom, prefill_sdpa_effective_dtype,
};
use napi::bindgen_prelude::*;

use crate::models::quantized_linear::{LinearProj, QuantizedLinear};

use super::config::Gemma4Config;
use super::layer_cache::Gemma4LayerCache;

/// Dense cache-hit attention lives behind its own module boundary so that the
/// gathered K/V cannot exist in this file as a pair of loose arrays. See that
/// module's header for why: both dense arms used to be one edit away from
/// handing raw, null-block-backed K/V to a window-blind kernel with the whole
/// crate still green.
#[cfg(not(feature = "test-hooks"))]
mod dense_cache_hit;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod dense_cache_hit;

use dense_cache_hit::{DenseCacheHitKv, GlobalDenseKernel, cache_hit_dense_window_arg};

mod policy_vis {
    use std::sync::OnceLock;

    use crate::array::{DType, MxArray};
    use crate::engine::decode_tuning::grouped_partition_stripes;
    use crate::nn::RoPE;
    use crate::transformer::paged_kv_cache_adapter::{
        DenseAttentionWindow, PagedAttentionV2Layout, PagedDecodeRouteHint,
    };
    use crate::transformer::paged_policy::{
        estimate_paged_pool_sdpa_bytes, estimate_varlen_paged_attention_bytes,
        prefill_sdpa_effective_dtype,
    };
    use napi::bindgen_prelude::*;

    use super::super::config::Gemma4Config;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CacheHitPrefillMode {
        /// Keep the physical paged pool authoritative and choose the compute
        /// operator from live memory headroom.
        Auto,
        /// Gather paged K/V inside the MLX graph and run matrix SDPA.
        ForceSdpa,
        /// Run compact varlen PagedAttention directly over the physical pool.
        ForceVarlen,
        /// Preserve the former duplicated-block-row PagedAttention bridge.
        ForceLegacy,
        /// Materialize K/V through the synchronous host-read fallback.
        ForceHostRead,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CacheHitPrefillPath {
        PagedPoolSdpa,
        PagedVarlen,
        PagedLegacy,
        HostRead,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CacheHitPrefillPlan {
        pub path: CacheHitPrefillPath,
        /// Sliding window of the KV group this chunk belongs to; `0` = global.
        ///
        /// The window is a property of the attention being computed, so it
        /// belongs to the plan alongside the route rather than being re-derived
        /// per branch. Every arm that computes attention must answer it: the two
        /// kernel routes read it off the adapter, and the two dense routes get it
        /// back from the windowed gather that hands them their K/V. There is
        /// deliberately no `Default` for this struct, so a new field or a new
        /// `CacheHitPrefillPath` variant cannot pick up a silent `0`, and the type
        /// is [`DenseAttentionWindow`] rather than `u32` so a literal cannot be
        /// written here either.
        pub sliding_window: DenseAttentionWindow,
        pub estimated_sdpa_bytes: u64,
        pub estimated_varlen_bytes: u64,
        pub live_headroom_bytes: Option<u64>,
    }

    pub const PREFILL_HEADROOM_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    pub const DECODE_CONTEXT_BUCKET_TOKENS: u32 = 4 * 1024;
    pub const DECODE_SDPA_CROSSOVER_TOKENS: u64 = 64 * 1024;
    pub const DECODE_FIXED_OVERHEAD_BYTES: u64 = 64 * 1024 * 1024;
    pub const DECODE_HEADROOM_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PagedDecodeMode {
        Auto,
        ForceSdpa,
        ForcePagedAttention,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PagedDecodePath {
        PagedPoolSdpa,
        PagedAttention,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PagedDecodeReason {
        ExplicitSdpa,
        ExplicitSdpaUnavailable,
        ExplicitPaged,
        DirectGroupedCandidate,
        SdpaFailedInBucket,
        GraphBackendUnavailable,
        UnsupportedDtype,
        UnsupportedGeometry,
        BelowMeasuredCrossover,
        UnknownHeadroom,
        ScratchEstimateOverflow,
        InsufficientHeadroom,
        AutoSdpaFits,
    }

    impl PagedDecodeReason {
        pub(super) fn as_str(self) -> &'static str {
            match self {
                Self::ExplicitSdpa => "explicit_sdpa",
                Self::ExplicitSdpaUnavailable => "explicit_sdpa_unavailable",
                Self::ExplicitPaged => "explicit_paged",
                Self::DirectGroupedCandidate => "direct_grouped_candidate",
                Self::SdpaFailedInBucket => "sdpa_failed_in_bucket",
                Self::GraphBackendUnavailable => "graph_backend_unavailable",
                Self::UnsupportedDtype => "unsupported_dtype",
                Self::UnsupportedGeometry => "unsupported_geometry",
                Self::BelowMeasuredCrossover => "below_measured_crossover",
                Self::UnknownHeadroom => "unknown_headroom",
                Self::ScratchEstimateOverflow => "scratch_estimate_overflow",
                Self::InsufficientHeadroom => "insufficient_headroom",
                Self::AutoSdpaFits => "auto_sdpa_fits",
            }
        }

        pub(super) fn signature(self) -> u64 {
            self as u64
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PagedDecodePlan {
        pub path: PagedDecodePath,
        pub reason: PagedDecodeReason,
        pub context_bucket_end: u64,
        pub estimated_per_invocation_bytes: Option<u64>,
        pub estimated_total_bytes: Option<u64>,
        pub live_headroom_bytes: Option<u64>,
        pub scratch_budget_bytes: Option<u64>,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct PagedDecodePolicyInput {
        pub mode: PagedDecodeMode,
        pub query_dtype: DType,
        pub cache_dtype: Option<DType>,
        pub context_bucket_end: u64,
        pub num_query_heads: u64,
        pub num_kv_heads: u64,
        pub head_dim: u64,
        pub block_size: u32,
        pub logical_full_attention_invocations: u64,
        pub graph_backend_available: bool,
        pub direct_grouped_candidate: bool,
        pub live_headroom_bytes: Option<u64>,
        pub sdpa_failed_in_bucket: bool,
    }

    pub fn parse_paged_decode_mode(route: Option<&str>) -> PagedDecodeMode {
        match route.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            None | Some("") | Some("auto") => PagedDecodeMode::Auto,
            Some("sdpa") | Some("paged_pool_sdpa") => PagedDecodeMode::ForceSdpa,
            Some("paged") | Some("paged_attention") => PagedDecodeMode::ForcePagedAttention,
            Some(_) => PagedDecodeMode::Auto,
        }
    }

    pub fn resolve_paged_decode_mode(
        route: Option<&str>,
        grouped_d512: Option<&str>,
    ) -> PagedDecodeMode {
        let explicit = parse_paged_decode_mode(route);
        let grouped_requested = parse_grouped_d512_selector(grouped_d512) == "force";
        if grouped_requested && matches!(explicit, PagedDecodeMode::Auto) {
            PagedDecodeMode::ForcePagedAttention
        } else {
            explicit
        }
    }

    /// Parse the D512 escape hatch with the dispatchers' exact, case-sensitive
    /// values. Auto takes the grouped kernel with the device rule's partitions;
    /// an explicit unsupported value remains the rollback switch.
    pub fn parse_grouped_d512_selector(value: Option<&str>) -> &'static str {
        match value {
            None | Some("1" | "on" | "auto" | "true") => "auto",
            Some("force") => "force",
            _ => "off",
        }
    }

    pub fn grouped_d512_diagnostic_config() -> (&'static str, Option<u32>) {
        static CONFIG: OnceLock<(String, Option<u32>)> = OnceLock::new();
        let config = CONFIG.get_or_init(|| {
            let selector_env = std::env::var("MLX_PAGED_GROUPED_D512").ok();
            let selector = parse_grouped_d512_selector(selector_env.as_deref());
            let stripes = std::env::var("MLX_PAGED_GROUPED_D512_STRIPES")
                .ok()
                .and_then(|value| value.parse::<u32>().ok())
                .filter(|value| matches!(value, 4 | 8 | 16 | 32 | 64 | 128 | 256));
            (selector.to_string(), stripes)
        });
        (config.0.as_str(), config.1)
    }

    /// The D512 reducer's partition policy (the dispatcher admits 4..=256).
    const GROUPED_D512_MAX_STRIPES: u32 = 256;

    pub fn grouped_d512_planned_stripes(
        selector: &str,
        override_stripes: Option<u32>,
        actual_context: u32,
        num_heads: i32,
        gpu_cores: u32,
    ) -> Option<u32> {
        // The kernel partitions contexts beyond one generic 512-token partition.
        // Explicit diagnostics always win over the device rule.
        (actual_context > 512 && selector != "off").then(|| {
            override_stripes.unwrap_or_else(|| {
                grouped_partition_stripes(
                    actual_context,
                    num_heads.max(1) as u32,
                    gpu_cores,
                    GROUPED_D512_MAX_STRIPES,
                )
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn grouped_d512_geometry_supported(
        query_dtype: DType,
        cache_dtype: Option<DType>,
        block_size: u32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
    ) -> bool {
        query_dtype == DType::BFloat16
            && cache_dtype == Some(DType::BFloat16)
            && block_size == 16
            && matches!(
                (num_heads, num_kv_heads),
                (8, 1) | (16, 1) | (16, 2) | (32, 4)
            )
            && head_dim == 512
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grouped_d512_kernel_candidate(
        selector: &str,
        override_stripes: Option<u32>,
        total_context: u32,
        query_dtype: DType,
        cache_dtype: Option<DType>,
        block_size: u32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        capability_confirmed: bool,
        gpu_cores: u32,
    ) -> (&'static str, Option<u32>) {
        let grouped_stripes = grouped_d512_planned_stripes(
            selector,
            override_stripes,
            total_context,
            num_heads,
            gpu_cores,
        );
        let exact_shape = grouped_d512_geometry_supported(
            query_dtype,
            cache_dtype,
            block_size,
            num_heads,
            num_kv_heads,
            head_dim,
        );
        if exact_shape && capability_confirmed && grouped_stripes.is_some() {
            ("grouped_d512_direct", grouped_stripes)
        } else {
            ("generic_v2", None)
        }
    }

    pub fn paged_decode_route_hint(requested_paged_kernel: &str) -> PagedDecodeRouteHint {
        if requested_paged_kernel == "grouped_d512_direct" {
            PagedDecodeRouteHint::ForceD512Staged
        } else {
            // The model-level decision is authoritative. Passing Auto here would
            // let the lower-level environment selector independently re-enable
            // grouped D512 and make diagnostics lie.
            PagedDecodeRouteHint::ForceGeneric
        }
    }

    pub fn paged_decode_mode() -> PagedDecodeMode {
        static MODE: OnceLock<PagedDecodeMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            let route = std::env::var("MLX_GEMMA4_PAGED_DECODE_ROUTE").ok();
            let grouped = std::env::var("MLX_PAGED_GROUPED_D512").ok();
            resolve_paged_decode_mode(route.as_deref(), grouped.as_deref())
        })
    }

    #[cfg(feature = "test-hooks")]
    pub fn estimate_decode_sdpa_gather_bytes(
        total_context: u64,
        num_kv_heads: u64,
        head_dim: u64,
        dtype_bytes: u64,
    ) -> u64 {
        total_context
            .saturating_mul(num_kv_heads)
            .saturating_mul(head_dim)
            .saturating_mul(dtype_bytes)
            // K + V, plus the contiguous copy of each selected block view.
            .saturating_mul(4)
    }

    pub fn decode_context_bucket_end(total_context: u32) -> u32 {
        total_context
            .max(1)
            .div_ceil(DECODE_CONTEXT_BUCKET_TOKENS)
            .saturating_mul(DECODE_CONTEXT_BUCKET_TOKENS)
    }

    fn checked_decode_sdpa_scratch(
        context: u64,
        num_query_heads: u64,
        num_kv_heads: u64,
        head_dim: u64,
        dtype_bytes: u64,
        logical_invocations: u64,
    ) -> Option<(u64, u64)> {
        let gather = context
            .checked_mul(num_kv_heads)?
            .checked_mul(head_dim)?
            .checked_mul(dtype_bytes)?
            // K + V, plus contiguous copies of both selected block views.
            .checked_mul(4)?;
        let scores = context
            .checked_mul(num_query_heads)?
            .checked_mul(dtype_bytes)?;
        let per_invocation = gather.checked_add(scores)?;
        let aggregate = per_invocation
            .checked_mul(logical_invocations)?
            .checked_add(DECODE_FIXED_OVERHEAD_BYTES)?;
        Some((per_invocation, aggregate))
    }

    pub fn decode_scratch_budget(live_headroom_bytes: u64) -> u64 {
        // Subtract the reserve first, then multiply as quotient+remainder so the
        // 90% safety factor itself cannot overflow.
        let after_reserve = live_headroom_bytes.saturating_sub(DECODE_HEADROOM_RESERVE_BYTES);
        (after_reserve / 10)
            .saturating_mul(9)
            .saturating_add((after_reserve % 10).saturating_mul(9) / 10)
    }

    pub fn logical_full_attention_invocation_count(config: &Gemma4Config) -> u64 {
        (0..config.num_hidden_layers.max(0) as usize)
            .filter(|&idx| config.is_global_layer(idx))
            .count() as u64
    }

    pub fn select_paged_decode_plan(input: PagedDecodePolicyInput) -> PagedDecodePlan {
        let effective_dtype = prefill_sdpa_effective_dtype(input.query_dtype, input.cache_dtype);
        let dtype_bytes = match effective_dtype {
            Some(DType::Float16 | DType::BFloat16) => 2,
            Some(DType::Float32) => 4,
            _ => 0,
        };
        let scratch = (dtype_bytes > 0).then(|| {
            checked_decode_sdpa_scratch(
                input.context_bucket_end,
                input.num_query_heads,
                input.num_kv_heads,
                input.head_dim,
                dtype_bytes,
                input.logical_full_attention_invocations,
            )
        });
        let (estimated_per_invocation_bytes, estimated_total_bytes) = match scratch {
            Some(Some((per_invocation, total))) => (Some(per_invocation), Some(total)),
            _ => (None, None),
        };
        let scratch_budget_bytes = input.live_headroom_bytes.map(decode_scratch_budget);
        let sdpa_constructible = input.graph_backend_available && dtype_bytes == 2;

        let (path, reason) = match input.mode {
            PagedDecodeMode::ForcePagedAttention => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::ExplicitPaged,
            ),
            PagedDecodeMode::ForceSdpa if sdpa_constructible => (
                PagedDecodePath::PagedPoolSdpa,
                PagedDecodeReason::ExplicitSdpa,
            ),
            PagedDecodeMode::ForceSdpa => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::ExplicitSdpaUnavailable,
            ),
            PagedDecodeMode::Auto if input.direct_grouped_candidate => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::DirectGroupedCandidate,
            ),
            PagedDecodeMode::Auto if input.sdpa_failed_in_bucket => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::SdpaFailedInBucket,
            ),
            PagedDecodeMode::Auto if !input.graph_backend_available => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::GraphBackendUnavailable,
            ),
            PagedDecodeMode::Auto
                if input.query_dtype != DType::BFloat16
                    || input.cache_dtype != Some(DType::BFloat16) =>
            {
                (
                    PagedDecodePath::PagedAttention,
                    PagedDecodeReason::UnsupportedDtype,
                )
            }
            PagedDecodeMode::Auto
                if input.block_size != 16
                    || input.num_query_heads != 16
                    || input.num_kv_heads != 2
                    || input.head_dim != 512
                    || input.logical_full_attention_invocations == 0 =>
            {
                (
                    PagedDecodePath::PagedAttention,
                    PagedDecodeReason::UnsupportedGeometry,
                )
            }
            PagedDecodeMode::Auto if input.context_bucket_end < DECODE_SDPA_CROSSOVER_TOKENS => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::BelowMeasuredCrossover,
            ),
            PagedDecodeMode::Auto if input.live_headroom_bytes.is_none() => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::UnknownHeadroom,
            ),
            PagedDecodeMode::Auto if estimated_total_bytes.is_none() => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::ScratchEstimateOverflow,
            ),
            PagedDecodeMode::Auto
                if estimated_total_bytes
                    .zip(scratch_budget_bytes)
                    .is_some_and(|(estimate, budget)| estimate <= budget) =>
            {
                (
                    PagedDecodePath::PagedPoolSdpa,
                    PagedDecodeReason::AutoSdpaFits,
                )
            }
            PagedDecodeMode::Auto => (
                PagedDecodePath::PagedAttention,
                PagedDecodeReason::InsufficientHeadroom,
            ),
        };

        PagedDecodePlan {
            path,
            reason,
            context_bucket_end: input.context_bucket_end,
            estimated_per_invocation_bytes,
            estimated_total_bytes,
            live_headroom_bytes: input.live_headroom_bytes,
            scratch_budget_bytes,
        }
    }

    pub fn parse_cache_hit_prefill_mode(route: Option<&str>) -> CacheHitPrefillMode {
        let Some(route) = route.map(str::trim) else {
            return CacheHitPrefillMode::Auto;
        };
        match route.to_ascii_lowercase().as_str() {
            "sdpa" | "paged_pool_sdpa" => CacheHitPrefillMode::ForceSdpa,
            "varlen" | "paged_varlen" => CacheHitPrefillMode::ForceVarlen,
            "legacy" | "paged_legacy" => CacheHitPrefillMode::ForceLegacy,
            "host" | "host_read" => CacheHitPrefillMode::ForceHostRead,
            _ => CacheHitPrefillMode::Auto,
        }
    }

    pub fn cache_hit_prefill_mode() -> CacheHitPrefillMode {
        static MODE: OnceLock<CacheHitPrefillMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            let route = std::env::var("MLX_GEMMA4_PAGED_PREFILL_ROUTE").ok();
            parse_cache_hit_prefill_mode(route.as_deref())
        })
    }

    /// Static part of the cache-hit prefill policy used before a chunk graph is
    /// built. The chunk planner must not sample live allocator state: that would
    /// make chunk boundaries depend on a transient probe that the per-layer route
    /// selection may observe differently later.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Gemma4PagedPrefillRoutePolicy {
        Auto,
        ForceVarlen,
        ForceLegacy,
        NonV2,
    }

    pub fn gemma4_paged_prefill_route_policy_for_mode(
        mode: CacheHitPrefillMode,
    ) -> Gemma4PagedPrefillRoutePolicy {
        match mode {
            CacheHitPrefillMode::Auto => Gemma4PagedPrefillRoutePolicy::Auto,
            CacheHitPrefillMode::ForceVarlen => Gemma4PagedPrefillRoutePolicy::ForceVarlen,
            CacheHitPrefillMode::ForceLegacy => Gemma4PagedPrefillRoutePolicy::ForceLegacy,
            CacheHitPrefillMode::ForceSdpa | CacheHitPrefillMode::ForceHostRead => {
                Gemma4PagedPrefillRoutePolicy::NonV2
            }
        }
    }

    pub fn gemma4_paged_prefill_route_policy() -> Gemma4PagedPrefillRoutePolicy {
        gemma4_paged_prefill_route_policy_for_mode(cache_hit_prefill_mode())
    }

    /// Pre-plan the V2 layout, if any, for a candidate compute chunk.
    ///
    /// Auto mode deliberately reuses the normal route planner with no live-memory
    /// sample. This is sufficient for the safety decision: an oversized varlen
    /// auxiliary layout estimates as `u64::MAX`, so both the pre-plan and the
    /// later live-memory plan must select SDPA. Gemma4's paged cache is BF16, hence
    /// the two-byte estimate matches the runtime cache-hit path.
    pub fn gemma4_paged_prefill_v2_layout_for_chunk(
        policy: Gemma4PagedPrefillRoutePolicy,
        query_tokens: u32,
        total_context: u32,
        num_query_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> Option<PagedAttentionV2Layout> {
        match policy {
            Gemma4PagedPrefillRoutePolicy::ForceVarlen => Some(PagedAttentionV2Layout::Varlen),
            Gemma4PagedPrefillRoutePolicy::ForceLegacy => {
                Some(PagedAttentionV2Layout::SingleRowBatch)
            }
            Gemma4PagedPrefillRoutePolicy::NonV2 => None,
            Gemma4PagedPrefillRoutePolicy::Auto => {
                let estimated_sdpa_bytes = estimate_paged_pool_sdpa_bytes(
                    query_tokens as u64,
                    total_context as u64,
                    num_query_heads as u64,
                    num_kv_heads as u64,
                    head_dim as u64,
                    2,
                    false,
                );
                let estimated_varlen_bytes = estimate_varlen_paged_attention_bytes(
                    query_tokens as u64,
                    total_context as u64,
                    num_query_heads as u64,
                    num_kv_heads as u64,
                    head_dim as u64,
                    2,
                );
                // Path only: this is an aux-buffer sizing decision shared by every
                // KV group, so there is no single window to speak of here. Route
                // choice is window-independent by construction, which is why this
                // does not need one.
                let path = select_cache_hit_prefill_path(
                    CacheHitPrefillMode::Auto,
                    query_tokens as u64,
                    estimated_sdpa_bytes,
                    estimated_varlen_bytes,
                    None,
                    true,
                );
                match path {
                    CacheHitPrefillPath::PagedVarlen => Some(PagedAttentionV2Layout::Varlen),
                    CacheHitPrefillPath::PagedLegacy => {
                        Some(PagedAttentionV2Layout::SingleRowBatch)
                    }
                    CacheHitPrefillPath::PagedPoolSdpa | CacheHitPrefillPath::HostRead => None,
                }
            }
        }
    }

    /// Route-selection core, deliberately independent of the sliding window.
    ///
    /// Route choice is a memory/geometry decision; the window is a correctness
    /// property that every route can now honour, so it must not steer routing --
    /// if it did, a windowed group could be pushed off an otherwise better route
    /// on a byte estimate. Keeping this split means the aux-buffer pre-plan
    /// (`gemma4_paged_prefill_v2_layout_for_chunk`), which has no KV group in
    /// scope because one chunk size serves every group, can ask for a path
    /// without inventing a window value it does not have.
    pub fn select_cache_hit_prefill_path(
        mode: CacheHitPrefillMode,
        query_tokens: u64,
        estimated_sdpa_bytes: u64,
        estimated_varlen_bytes: u64,
        live_headroom_bytes: Option<u64>,
        graph_backend_available: bool,
    ) -> CacheHitPrefillPath {
        match mode {
            CacheHitPrefillMode::ForceSdpa if graph_backend_available => {
                CacheHitPrefillPath::PagedPoolSdpa
            }
            CacheHitPrefillMode::ForceVarlen if graph_backend_available => {
                CacheHitPrefillPath::PagedVarlen
            }
            CacheHitPrefillMode::ForceLegacy => CacheHitPrefillPath::PagedLegacy,
            CacheHitPrefillMode::ForceHostRead => CacheHitPrefillPath::HostRead,
            CacheHitPrefillMode::Auto if graph_backend_available => match live_headroom_bytes {
                Some(headroom) => {
                    let budget = headroom
                        .saturating_sub(PREFILL_HEADROOM_RESERVE_BYTES)
                        .saturating_mul(9)
                        / 10;
                    if query_tokens <= 8 {
                        CacheHitPrefillPath::PagedVarlen
                    } else if estimated_sdpa_bytes <= budget {
                        CacheHitPrefillPath::PagedPoolSdpa
                    } else if estimated_varlen_bytes <= budget
                        || estimated_varlen_bytes <= estimated_sdpa_bytes
                    {
                        CacheHitPrefillPath::PagedVarlen
                    } else {
                        CacheHitPrefillPath::PagedPoolSdpa
                    }
                }
                None => {
                    if query_tokens > 8 && estimated_sdpa_bytes < estimated_varlen_bytes {
                        CacheHitPrefillPath::PagedPoolSdpa
                    } else {
                        CacheHitPrefillPath::PagedVarlen
                    }
                }
            },
            CacheHitPrefillMode::Auto
            | CacheHitPrefillMode::ForceSdpa
            | CacheHitPrefillMode::ForceVarlen => CacheHitPrefillPath::HostRead,
        }
    }

    /// Choose a cache-hit prefill route and bind the sliding window to it.
    ///
    /// `sliding_window` is a required input with no default: it is carried on the
    /// returned plan so that every arm which computes attention has to answer it.
    /// Every route can express a window -- the two kernel routes hand it to the
    /// Metal kernel, the two dense routes mask with it -- so no route is refused
    /// and no legal turn can be rejected.
    pub fn select_cache_hit_prefill_plan(
        mode: CacheHitPrefillMode,
        sliding_window: DenseAttentionWindow,
        query_tokens: u64,
        estimated_sdpa_bytes: u64,
        estimated_varlen_bytes: u64,
        live_headroom_bytes: Option<u64>,
        graph_backend_available: bool,
    ) -> CacheHitPrefillPlan {
        CacheHitPrefillPlan {
            path: select_cache_hit_prefill_path(
                mode,
                query_tokens,
                estimated_sdpa_bytes,
                estimated_varlen_bytes,
                live_headroom_bytes,
                graph_backend_available,
            ),
            sliding_window,
            estimated_sdpa_bytes,
            estimated_varlen_bytes,
            live_headroom_bytes,
        }
    }

    /// Trim mask to match K/V sequence length (e.g. after RotatingKVCache eviction).
    pub fn trim_mask(mask: Option<&MxArray>, kv_len: i64) -> Result<Option<MxArray>> {
        match mask {
            Some(m) => {
                let mask_len = m.shape_at(3)?;
                if mask_len == kv_len {
                    Ok(Some(m.clone()))
                } else if mask_len > kv_len {
                    Ok(Some(m.slice_axis(3, mask_len - kv_len, mask_len)?))
                } else {
                    Err(Error::from_reason(format!(
                        "Gemma4 attention mask is shorter than K/V: mask_len={mask_len}, kv_len={kv_len}"
                    )))
                }
            }
            None => Ok(None),
        }
    }

    // ============================================
    // Gemma4 Proportional RoPE (global layers)
    // ============================================

    /// Gemma4 proportional RoPE for global attention layers.
    ///
    /// 1:1 port of mlx-lm `ProportionalRoPE` (rope_utils.py).
    /// Builds inf-padded frequencies (`[dims / 2]`) and delegates to [`RoPE::with_freqs`].
    /// Non-rotated dimensions get `inf` frequency → no rotation (identity).
    ///
    /// Key insight: exponent denominator = full `dims` (head_size), not `rotated_dims`.
    /// Only `partial_rotary_factor` fraction of dims are actually rotated.
    pub struct Gemma4ProportionalRoPE(RoPE);

    impl Gemma4ProportionalRoPE {
        /// Create proportional RoPE for global attention.
        ///
        /// Matches mlx-lm rope_utils.py:ProportionalRoPE.__init__
        ///
        /// # Arguments
        /// * `dims` - Full head dimension (e.g. 512)
        /// * `partial_rotary_factor` - Fraction of dims to rotate (e.g. 0.25)
        /// * `base` - RoPE theta (e.g. 1_000_000.0)
        pub fn new(dims: i32, partial_rotary_factor: f64, base: f64) -> Result<Self> {
            // rotated_dims = int(dims * partial_rotary_factor)
            let rotated_dims = (dims as f64 * partial_rotary_factor) as i32;
            let half_rotated = (rotated_dims / 2) as usize;
            let half_dims = (dims / 2) as usize;
            let nope_dims = half_dims - half_rotated;

            // freqs = concat([base^(arange(0,rotated_dims,2)/dims), full(inf, nope_dims)])
            let mut freqs_data: Vec<f32> = Vec::with_capacity(half_dims);
            for i in 0..half_rotated {
                let exponent = (2 * i) as f64 / dims as f64;
                freqs_data.push(base.powf(exponent) as f32);
            }
            // Pad with inf for non-rotated dimensions (identity rotation)
            freqs_data.extend(std::iter::repeat_n(f32::INFINITY, nope_dims));

            let freqs = MxArray::from_float32(&freqs_data, &[half_dims as i64])?;
            Ok(Self(RoPE::with_freqs(dims, false, freqs, None)))
        }

        pub(super) fn into_rope(self) -> RoPE {
            self.0
        }

        /// Apply proportional RoPE to tensor in [B, H, T, D] format.
        pub fn forward(&self, x: &MxArray, offset: i32) -> Result<MxArray> {
            self.0.forward(x, Some(offset))
        }
    }
}

use policy_vis::grouped_d512_geometry_supported;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use policy_vis::*;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use policy_vis::*;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn estimate_paged_pool_sdpa_bytes_for_test(
    query_tokens: u64,
    total_context: u64,
    num_query_heads: u64,
    num_kv_heads: u64,
    head_dim: u64,
    dtype_bytes: u64,
    has_explicit_mask: bool,
) -> u64 {
    estimate_paged_pool_sdpa_bytes(
        query_tokens,
        total_context,
        num_query_heads,
        num_kv_heads,
        head_dim,
        dtype_bytes,
        has_explicit_mask,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn estimate_varlen_paged_attention_bytes_for_test(
    query_tokens: u64,
    total_context: u64,
    num_query_heads: u64,
    num_kv_heads: u64,
    head_dim: u64,
    dtype_bytes: u64,
) -> u64 {
    estimate_varlen_paged_attention_bytes(
        query_tokens,
        total_context,
        num_query_heads,
        num_kv_heads,
        head_dim,
        dtype_bytes,
    )
}

// ============================================
// Gemma4 Attention
// ============================================

/// Gemma4 multi-head attention with QKV normalization and dual RoPE.
///
/// Key differences from Qwen3.5 attention:
/// 1. No gating (standard attention, not gated)
/// 2. Sliding layers: full RoPE rotation with theta=10K
/// 3. Global layers: proportional RoPE rotation with theta=1M (head_size denominator)
/// 4. Different head dimensions per layer type (sliding vs global)
/// 5. Optional K=V sharing (keys and values share projection weights)
/// 6. Values are also RMS-normalized (scale-free, no learnable weight)
/// 7. Attention scale = 1.0 (QK norm handles scaling; no query_pre_attn_scalar)
pub struct Gemma4Attention {
    q_proj: LinearProj,
    k_proj: LinearProj,
    v_proj: Option<LinearProj>, // None when attention_k_eq_v=true
    o_proj: LinearProj,

    q_norm: RMSNorm,
    k_norm: RMSNorm,
    /// V norm epsilon (scale-free: passes weight=None to rms_norm, matching Python RMSNormNoScale)
    v_norm_eps: f32,

    rope: RoPE,

    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    /// Logical full-attention calls in one decoder pass. This includes
    /// KV-shared aliases, because each alias runs its own Q/attention compute
    /// even though it reuses an anchor's physical K/V slot.
    logical_full_attention_invocations: u64,
    k_is_v: bool,
}

impl Gemma4Attention {
    pub fn new(config: &Gemma4Config, layer_idx: usize) -> Result<Self> {
        let is_sliding = config.is_sliding_layer(layer_idx);
        let is_global = !is_sliding;

        let hidden_size = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.effective_kv_heads(is_global);
        let head_dim = config.effective_head_dim(is_global);
        let logical_full_attention_invocations = logical_full_attention_invocation_count(config);
        let has_bias = config.attention_bias;

        // K=V sharing only applies to global (full attention) layers.
        // vLLM: use_k_eq_v = self.is_full_attention and config.attention_k_eq_v
        let k_is_v = is_global && config.attention_k_eq_v;

        let q_proj = Linear::new(
            hidden_size as u32,
            (num_heads * head_dim) as u32,
            Some(has_bias),
        )?;
        let k_proj = Linear::new(
            hidden_size as u32,
            (num_kv_heads * head_dim) as u32,
            Some(has_bias),
        )?;

        // When k_is_v, we skip v_proj entirely and reuse k_proj output
        let v_proj = if k_is_v {
            None
        } else {
            Some(LinearProj::Standard(Linear::new(
                hidden_size as u32,
                (num_kv_heads * head_dim) as u32,
                Some(has_bias),
            )?))
        };

        let o_proj = Linear::new(
            (num_heads * head_dim) as u32,
            hidden_size as u32,
            Some(has_bias),
        )?;

        let q_norm = RMSNorm::new(head_dim as u32, Some(config.rms_norm_eps))?;
        let k_norm = RMSNorm::new(head_dim as u32, Some(config.rms_norm_eps))?;
        // V norm is scale-free: passes weight=None to rms_norm
        // Matches Python's RMSNormNoScale: mx.fast.rms_norm(x, None, eps)
        let v_norm_eps = config.rms_norm_eps as f32;

        // RoPE: sliding uses standard RoPE (theta=10K, dims=head_dim).
        // Global uses proportional RoPE (theta=1M, partial rotation via RoPE::with_freqs).
        let rope = if is_sliding {
            RoPE::new(
                config.rope_dims_sliding(),
                Some(false),
                Some(config.rope_local_base_freq),
                None,
            )
        } else {
            Gemma4ProportionalRoPE::new(
                head_dim,                     // full head dimension (e.g. 512)
                config.partial_rotary_factor, // fraction of dims to rotate (e.g. 0.25)
                config.rope_theta,            // 1M
            )?
            .into_rope()
        };

        Ok(Self {
            q_proj: LinearProj::Standard(q_proj),
            k_proj: LinearProj::Standard(k_proj),
            v_proj,
            o_proj: LinearProj::Standard(o_proj),
            q_norm,
            k_norm,
            v_norm_eps,
            rope,
            num_heads,
            num_kv_heads,
            head_dim,
            logical_full_attention_invocations,
            k_is_v,
        })
    }

    /// Forward pass.
    ///
    /// # Arguments
    /// * `x` - Input [B, T, hidden_size]
    /// * `mask` - Attention mask
    /// * `cache` - Layer cache (KVCache for global, RotatingKVCache for sliding)
    pub fn forward(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut Gemma4LayerCache>,
        needs_stash: bool,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let trace_enabled = inference_trace_enabled();

        // Q/K/V projections.
        let queries = self.q_proj.forward(x)?;
        let keys = self.k_proj.forward(x)?;
        let values = if self.k_is_v {
            keys.clone()
        } else {
            self.v_proj
                .as_ref()
                .ok_or_else(|| Error::from_reason("Gemma4 non-shared V projection"))?
                .forward(x)?
        };

        // Reshape to [B, T, H, D]
        let queries =
            queries.reshape(&[batch, seq_len, self.num_heads as i64, self.head_dim as i64])?;
        let keys = keys.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values = values.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;

        // QKV normalization
        let queries = self.q_norm.forward(&queries)?;
        let keys = self.k_norm.forward(&keys)?;
        // V norm: scale-free (weight=None), matching Python's RMSNormNoScale
        let values = rms_norm_unscaled(&values, self.v_norm_eps)?;

        // Transpose to [B, H, T, D] BEFORE RoPE
        let queries = queries.transpose(Some(&[0, 2, 1, 3]))?;
        let keys = keys.transpose(Some(&[0, 2, 1, 3]))?;
        let values = values.transpose(Some(&[0, 2, 1, 3]))?;

        // Apply RoPE with cache offset
        let offset = cache.as_ref().map_or(0, |c| c.get_offset());
        let queries = self.rope.forward(&queries, Some(offset))?;
        let keys = self.rope.forward(&keys, Some(offset))?;

        // Update cache
        let (keys, values) = if let Some(c) = cache {
            if needs_stash {
                c.update_and_fetch_stash(&keys, &values)?
            } else {
                c.update_and_fetch(&keys, &values)?
            }
        } else {
            (keys, values)
        };

        let mask = trim_mask(mask, keys.shape_at(2)?)?;
        if trace_enabled && offset > 0 && seq_len > 1 {
            write_inference_trace(format_args!(
                "[MLX_TRACE] gemma4 attention_flat_kv_ready offset_before={} seq_len={} kv_len={} mask_len={} needs_stash={}",
                offset,
                seq_len,
                keys.shape_at(2).unwrap_or(-1),
                mask.as_ref().and_then(|m| m.shape_at(3).ok()).unwrap_or(0),
                needs_stash
            ));
        }

        if trace_enabled && offset > 0 && seq_len > 1 {
            write_inference_trace(format_args!(
                "[MLX_TRACE] gemma4 attention_flat_sdpa_start offset_before={} seq_len={} q_heads={} kv_heads={} kv_len={} mask={}",
                offset,
                seq_len,
                queries.shape_at(1).unwrap_or(-1),
                keys.shape_at(1).unwrap_or(-1),
                keys.shape_at(2).unwrap_or(-1),
                if mask.is_some() { "explicit" } else { "causal" }
            ));
        }

        // Scaled dot-product attention with scale=1.0
        let output = if let Some(ref m) = mask {
            scaled_dot_product_attention(&queries, &keys, &values, 1.0, Some(m))?
        } else if seq_len > 1 {
            scaled_dot_product_attention_causal(&queries, &keys, &values, 1.0)?
        } else {
            scaled_dot_product_attention(&queries, &keys, &values, 1.0, None)?
        };
        if trace_enabled && offset > 0 && seq_len > 1 {
            write_inference_trace(format_args!(
                "[MLX_TRACE] gemma4 attention_flat_sdpa_done offset_before={} seq_len={} kv_len={}",
                offset,
                seq_len,
                keys.shape_at(2).unwrap_or(-1)
            ));
        }

        // Transpose back [B, H, T, D] → [B, T, H*D]
        let output = output.transpose(Some(&[0, 2, 1, 3]))?;
        let output = output.reshape(&[batch, seq_len, (self.num_heads * self.head_dim) as i64])?;

        // Output projection
        self.o_proj.forward(&output)
    }

    /// Forward pass for KV-shared layers.
    ///
    /// Only computes queries; keys and values come from the anchor layer's cache.
    /// The anchor's K/V already have RoPE applied and are in [B, H, T, D] format.
    ///
    /// # Arguments
    /// * `x` - Input [B, T, hidden_size]
    /// * `mask` - Attention mask (may need to be adjusted for anchor's sequence length)
    /// * `shared_keys` - [B, H_kv, T_anchor, D] from anchor layer's cache (RoPE applied)
    /// * `shared_values` - [B, H_kv, T_anchor, D] from anchor layer's cache
    /// * `cache_offset` - RoPE offset for queries (total tokens seen so far, from anchor cache)
    pub fn forward_shared(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        shared_keys: &MxArray,
        shared_values: &MxArray,
        cache_offset: i32,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;

        // Only compute queries
        let queries = self.q_proj.forward(x)?;
        let queries =
            queries.reshape(&[batch, seq_len, self.num_heads as i64, self.head_dim as i64])?;
        let queries = self.q_norm.forward(&queries)?;

        // Transpose to [B, H, T, D] before RoPE
        let queries = queries.transpose(Some(&[0, 2, 1, 3]))?;

        // Apply RoPE to queries using the anchor's cache offset
        let queries = self.rope.forward(&queries, Some(cache_offset))?;

        let mask = trim_mask(mask, shared_keys.shape_at(2)?)?;

        // Use shared K/V directly (already [B, H_kv, T, D] with RoPE applied)
        let output = if let Some(ref m) = mask {
            scaled_dot_product_attention(&queries, shared_keys, shared_values, 1.0, Some(m))?
        } else if seq_len > 1 {
            scaled_dot_product_attention_causal(&queries, shared_keys, shared_values, 1.0)?
        } else {
            scaled_dot_product_attention(&queries, shared_keys, shared_values, 1.0, None)?
        };

        // Transpose back [B, H, T, D] -> [B, T, H*D]
        let output = output.transpose(Some(&[0, 2, 1, 3]))?;
        let output = output.reshape(&[batch, seq_len, (self.num_heads * self.head_dim) as i64])?;

        // Output projection
        self.o_proj.forward(&output)
    }

    /// Compute one decode token against the authoritative physical paged K/V
    /// pool. The storage policy never changes: the SDPA route gathers compact
    /// graph views of the active request, while the PagedAttention route reads
    /// the same pool in place.
    fn forward_paged_single_token_attention(
        &self,
        x: &MxArray,
        queries_bhtd: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        total_ctx: u32,
    ) -> Result<MxArray> {
        let mode = paged_decode_mode();
        let query_dtype = queries_bhtd.dtype()?;
        let cache_dtype = adapter.prefill_sdpa_cache_dtype();
        let configured_mode = match mode {
            PagedDecodeMode::Auto => "auto",
            PagedDecodeMode::ForceSdpa => "sdpa",
            PagedDecodeMode::ForcePagedAttention => "paged_attention",
        };
        let context_bucket_end = decode_context_bucket_end(total_ctx);
        let memory_snapshot = adapter.decode_memory_snapshot(context_bucket_end);
        let live_headroom = live_headroom(memory_snapshot, None).selected_bytes;
        let (grouped_selector, grouped_stripe_override) = grouped_d512_diagnostic_config();
        let gpu_cores = gpu_core_count();
        let grouped_policy_eligible = grouped_d512_geometry_supported(
            query_dtype,
            cache_dtype,
            adapter.block_size(),
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        ) && grouped_d512_planned_stripes(
            grouped_selector,
            grouped_stripe_override,
            total_ctx,
            self.num_heads,
            gpu_cores,
        )
        .is_some();
        let grouped_capability = grouped_policy_eligible
            .then(|| adapter.grouped_d512_decode_capability(query_dtype, self.num_heads));
        let grouped_capability_confirmed = matches!(grouped_capability, Some(Ok(true)));
        let grouped_capability_error = grouped_capability
            .as_ref()
            .and_then(|result| result.as_ref().err())
            .cloned();
        let grouped_capability_probed = grouped_capability.is_some();
        // The custom primitive is lazy, so this is the exact shape/env
        // candidate after the immutable Metal capability probe, not a
        // model/checkpoint identifier.
        let (grouped_paged_candidate, grouped_stripes) = grouped_d512_kernel_candidate(
            grouped_selector,
            grouped_stripe_override,
            total_ctx,
            query_dtype,
            cache_dtype,
            adapter.block_size(),
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            grouped_capability_confirmed,
            gpu_cores,
        );
        let requested_paged_kernel =
            if mode == PagedDecodeMode::ForcePagedAttention && grouped_selector != "force" {
                "generic_v2"
            } else {
                grouped_paged_candidate
            };
        let requested_grouped_stripes = (requested_paged_kernel == "grouped_d512_direct")
            .then_some(grouped_stripes)
            .flatten();
        let plan = select_paged_decode_plan(PagedDecodePolicyInput {
            mode,
            query_dtype,
            cache_dtype,
            context_bucket_end: u64::from(context_bucket_end),
            num_query_heads: self.num_heads as u64,
            num_kv_heads: self.num_kv_heads as u64,
            head_dim: self.head_dim as u64,
            block_size: adapter.block_size(),
            logical_full_attention_invocations: self.logical_full_attention_invocations,
            graph_backend_available: crate::engine::persistence::paged_kv_backend_available(),
            direct_grouped_candidate: grouped_paged_candidate != "generic_v2",
            live_headroom_bytes: live_headroom,
            sdpa_failed_in_bucket: adapter.decode_sdpa_failed(context_bucket_end),
        });
        let physical_full_attention_layers = adapter.physical_layer_count();
        let estimated_per_invocation_mib = plan
            .estimated_per_invocation_bytes
            .map(|bytes| bytes as f64 / (1024.0 * 1024.0));
        let estimated_total_scratch_mib = plan
            .estimated_total_bytes
            .map(|bytes| bytes as f64 / (1024.0 * 1024.0));
        let live_headroom_mib = plan
            .live_headroom_bytes
            .map(|bytes| bytes as f64 / (1024.0 * 1024.0));
        let scratch_budget_mib = plan
            .scratch_budget_bytes
            .map(|bytes| bytes as f64 / (1024.0 * 1024.0));

        let mut sdpa_fell_back = false;
        if plan.path == PagedDecodePath::PagedPoolSdpa {
            // The window-blind gather, deliberately. On DECODE a windowed group
            // never reaches this arm: `cache_dtype` above is
            // `prefill_sdpa_cache_dtype()`, which is `None` for a sliding
            // group, so `select_paged_decode_plan` computes `dtype_bytes == 0`,
            // `sdpa_constructible == false`, and hands back
            // `PagedDecodePath::PagedAttention` -- the kernel that takes the
            // window as an argument. If that routing guard were ever removed,
            // the gather's own refusal turns this into a logged fallback to the
            // paged kernel rather than a silent window-blind decode.
            match adapter.gather_kv_for_prefill_sdpa(paged_idx, total_ctx) {
                Ok((keys, values)) => {
                    match scaled_dot_product_attention(queries_bhtd, &keys, &values, 1.0, None) {
                        Ok(output) => {
                            if paged_idx == 0
                                && adapter.should_report_decode_route(
                                    context_bucket_end,
                                    plan.reason.signature(),
                                )
                            {
                                tracing::info!(
                                    target: "mlx_core::inference",
                                    event = "gemma4_paged_decode_route",
                                    configured_mode,
                                    path = "paged_pool_sdpa",
                                    route_reason = plan.reason.as_str(),
                                    physical_pool_authoritative = true,
                                    requested_paged_kernel,
                                    grouped_capability_probed,
                                    grouped_capability_confirmed,
                                    grouped_capability_error = ?grouped_capability_error,
                                    grouped_selector,
                                    grouped_stripes = ?requested_grouped_stripes,
                                    total_context_tokens = total_ctx,
                                    context_bucket_end_tokens = plan.context_bucket_end,
                                    num_query_heads = self.num_heads,
                                    num_kv_heads = self.num_kv_heads,
                                    head_dim = self.head_dim,
                                    physical_full_attention_layers,
                                    logical_full_attention_invocations =
                                        self.logical_full_attention_invocations,
                                    estimated_per_invocation_mib = ?estimated_per_invocation_mib,
                                    estimated_total_scratch_mib = ?estimated_total_scratch_mib,
                                    live_headroom_mib = ?live_headroom_mib,
                                    scratch_budget_mib = ?scratch_budget_mib,
                                    "Gemma4 paged decode attention route selected"
                                );
                            }
                            return output.astype(x.dtype()?);
                        }
                        Err(err) => {
                            adapter.mark_decode_sdpa_failed(context_bucket_end);
                            sdpa_fell_back = true;
                            if adapter.should_report_decode_fallback(context_bucket_end) {
                                tracing::warn!(
                                    target: "mlx_core::inference",
                                    event = "gemma4_paged_decode_fallback",
                                    layer = paged_idx,
                                    configured_mode,
                                    failed_path = "paged_pool_sdpa",
                                    stage = "sdpa",
                                    context_bucket_end_tokens = context_bucket_end,
                                    physical_pool_authoritative = true,
                                    error = %err,
                                    "Gemma4 paged decode SDPA construction failed"
                                );
                            }
                        }
                    }
                }
                Err(err) => {
                    adapter.mark_decode_sdpa_failed(context_bucket_end);
                    sdpa_fell_back = true;
                    if adapter.should_report_decode_fallback(context_bucket_end) {
                        tracing::warn!(
                            target: "mlx_core::inference",
                            event = "gemma4_paged_decode_fallback",
                            layer = paged_idx,
                            configured_mode,
                            failed_path = "paged_pool_sdpa",
                            stage = "paged_pool_gather",
                            context_bucket_end_tokens = context_bucket_end,
                            physical_pool_authoritative = true,
                            error = %err,
                            "Gemma4 paged decode compact K/V gather failed"
                        );
                    }
                }
            }
        }

        let queries_3d = queries_bhtd.squeeze(Some(&[2]))?.reshape(&[
            1,
            self.num_heads as i64,
            self.head_dim as i64,
        ])?;
        let paged_route_hint = paged_decode_route_hint(requested_paged_kernel);
        let attn_3d = adapter
            .gather_kv_for_decode_graph_with_plan(
                paged_idx,
                &queries_3d,
                1.0,
                1.0,
                paged_route_hint,
                requested_grouped_stripes.unwrap_or(0),
            )
            .map_err(napi::Error::from_reason)?;
        let effective_paged_reason = if sdpa_fell_back {
            PagedDecodeReason::SdpaFailedInBucket
        } else {
            plan.reason
        };
        let selected_paged_backend = if paged_route_hint == PagedDecodeRouteHint::ForceD512Staged {
            "grouped_d512_direct"
        } else {
            "generic_v2"
        };
        if paged_idx == 0
            && adapter.should_report_decode_route(
                context_bucket_end,
                (1 << 63) | effective_paged_reason.signature(),
            )
        {
            tracing::info!(
                target: "mlx_core::inference",
                event = "gemma4_paged_decode_route",
                configured_mode,
                path = "paged_attention",
                route_reason = effective_paged_reason.as_str(),
                physical_pool_authoritative = true,
                requested_paged_kernel,
                selected_paged_backend,
                grouped_capability_probed,
                grouped_capability_confirmed,
                grouped_capability_error = ?grouped_capability_error,
                grouped_selector,
                grouped_stripes = ?requested_grouped_stripes,
                total_context_tokens = total_ctx,
                context_bucket_end_tokens = plan.context_bucket_end,
                num_query_heads = self.num_heads,
                num_kv_heads = self.num_kv_heads,
                head_dim = self.head_dim,
                physical_full_attention_layers,
                logical_full_attention_invocations =
                    self.logical_full_attention_invocations,
                estimated_per_invocation_mib = ?estimated_per_invocation_mib,
                estimated_total_scratch_mib = ?estimated_total_scratch_mib,
                live_headroom_mib = ?live_headroom_mib,
                scratch_budget_mib = ?scratch_budget_mib,
                "Gemma4 paged decode attention route selected"
            );
        }
        let attn_3d = attn_3d.astype(x.dtype()?)?;
        attn_3d.reshape(&[1, self.num_heads as i64, 1, self.head_dim as i64])
    }

    /// Compute a multi-token cache-hit prefill while keeping the physical
    /// paged K/V pool authoritative.
    ///
    /// The operator policy is intentionally independent from storage:
    /// matrix SDPA gathers K/V through graph-native pool views, compact
    /// varlen attention consumes one block-table row for the request, and the
    /// former per-query duplicated-row bridge remains a diagnostic fallback.
    ///
    /// The route mode is read here and passed down rather than read inside the
    /// body. `cache_hit_prefill_mode()` caches the environment in a
    /// `OnceLock`, so a body that read it directly could only ever be
    /// exercised on ONE route per process -- which is why both dense arms
    /// survived every mutation until this seam existed. Production behaviour is
    /// unchanged: this is still the only production source of `mode`, still one
    /// `OnceLock` read per invocation.
    fn forward_paged_cache_hit_prefill(
        &self,
        x: &MxArray,
        queries_bhtd: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        cached_prefix_len: u32,
    ) -> Result<MxArray> {
        self.forward_paged_cache_hit_prefill_with_mode(
            x,
            queries_bhtd,
            adapter,
            paged_idx,
            cached_prefix_len,
            cache_hit_prefill_mode(),
        )
    }

    /// [`Self::forward_paged_cache_hit_prefill`] with the route mode injected.
    ///
    /// Exists so a test can drive every arm of the real dispatcher in one
    /// process. Do NOT call this from production code: production must go
    /// through the wrapper so the mode stays a single process-wide decision.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged_cache_hit_prefill_with_mode(
        &self,
        x: &MxArray,
        queries_bhtd: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        cached_prefix_len: u32,
        mode: CacheHitPrefillMode,
    ) -> Result<MxArray> {
        self.forward_paged_cache_hit_prefill_with_mode_impl(
            x,
            queries_bhtd,
            adapter,
            paged_idx,
            cached_prefix_len,
            mode,
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    fn forward_paged_cache_hit_prefill_with_mode(
        &self,
        x: &MxArray,
        queries_bhtd: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        cached_prefix_len: u32,
        mode: CacheHitPrefillMode,
    ) -> Result<MxArray> {
        self.forward_paged_cache_hit_prefill_with_mode_impl(
            x,
            queries_bhtd,
            adapter,
            paged_idx,
            cached_prefix_len,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_cache_hit_prefill_with_mode_impl(
        &self,
        x: &MxArray,
        queries_bhtd: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        cached_prefix_len: u32,
        mode: CacheHitPrefillMode,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let total_ctx = cached_prefix_len
            .checked_add(seq_len as u32)
            .ok_or_else(|| Error::from_reason("Gemma4 cache-hit prefill context overflow"))?;
        // Every graph-native paged bridge currently accepts one request. The
        // former call sites applied this guard individually; keep it in the
        // shared policy so a future batched caller cannot squeeze/broadcast
        // the wrong request shape.
        let graph_backend_available =
            batch == 1 && crate::engine::persistence::paged_kv_backend_available();
        // The single point where the window enters cache-hit prefill. Both
        // entry points (`forward_paged` and `forward_paged_shared`) funnel
        // through this method, and a `SharedOnSliding` layer is handed its
        // anchor's group adapter -- `adapter_mut(kind.group_id())`, and a
        // shared layer shares its anchor's `group_id` -- so this read is the
        // sliding window for both. `DenseAttentionWindow` has no public
        // constructor, so this line cannot be mutated to a literal `0`; the
        // dense arms below additionally take the window back from the same
        // adapter call that produces their K/V.
        let sliding_window = adapter.dense_attention_window();
        let effective_sdpa_dtype =
            prefill_sdpa_effective_dtype(queries_bhtd.dtype()?, adapter.prefill_sdpa_cache_dtype());
        let dtype_bytes = match effective_sdpa_dtype {
            Some(DType::Float16 | DType::BFloat16) => 2,
            Some(DType::Float32) | None => 4,
            Some(_) => 4,
        };
        let estimated_sdpa_bytes = estimate_paged_pool_sdpa_bytes(
            seq_len as u64,
            total_ctx as u64,
            self.num_heads as u64,
            self.num_kv_heads as u64,
            self.head_dim as u64,
            dtype_bytes,
            false,
        )
        // A windowed group's dense route now also materializes a
        // `[1, 1, seq_len, total_ctx]` bool keep-mask. Charge it to the SDPA
        // estimate so the routing probe sees memory the route actually
        // allocates -- at 512 x 100k that is ~51 MB the estimate used to miss.
        // Charged only when the mask is actually built, i.e. when the window
        // bites (`cache_hit_dense_window_arg`); a non-biting window keeps the
        // fused causal kernel and allocates no mask.
        .saturating_add(
            if cache_hit_dense_window_arg(sliding_window, cached_prefix_len, seq_len).is_some() {
                (seq_len as u64).saturating_mul(total_ctx as u64)
            } else {
                0
            },
        );
        let estimated_varlen_bytes = estimate_varlen_paged_attention_bytes(
            seq_len as u64,
            total_ctx as u64,
            self.num_heads as u64,
            self.num_kv_heads as u64,
            self.head_dim as u64,
            dtype_bytes,
        );
        let memory_probe_performed =
            mode == CacheHitPrefillMode::Auto && seq_len > 8 && graph_backend_available;
        let live_headroom = if memory_probe_performed {
            live_headroom(adapter.prefill_memory_snapshot(), None)
        } else {
            LivePrefillHeadroom::default()
        };
        let plan = select_cache_hit_prefill_plan(
            mode,
            sliding_window,
            seq_len as u64,
            estimated_sdpa_bytes,
            estimated_varlen_bytes,
            live_headroom.selected_bytes,
            graph_backend_available,
        );
        let configured_mode = match mode {
            CacheHitPrefillMode::Auto => "auto",
            CacheHitPrefillMode::ForceSdpa => "sdpa",
            CacheHitPrefillMode::ForceVarlen => "varlen",
            CacheHitPrefillMode::ForceLegacy => "legacy",
            CacheHitPrefillMode::ForceHostRead => "host_read",
        };
        let planned_path = match plan.path {
            CacheHitPrefillPath::PagedPoolSdpa => "paged_pool_sdpa",
            CacheHitPrefillPath::PagedVarlen => "paged_attention_varlen",
            CacheHitPrefillPath::PagedLegacy => "paged_attention_legacy",
            CacheHitPrefillPath::HostRead => "host_read",
        };
        let report_route = paged_idx == 0 && seq_len > 8;
        if report_route {
            tracing::info!(
                target: "mlx_core::inference",
                event = "gemma4_cache_hit_prefill_plan",
                layer = paged_idx,
                suffix_tokens = seq_len,
                cached_prefix_tokens = cached_prefix_len,
                total_context_tokens = total_ctx,
                configured_mode,
                planned_path,
                sliding_window = plan.sliding_window.tokens(),
                graph_backend_available,
                effective_sdpa_dtype = ?effective_sdpa_dtype,
                estimated_sdpa_mib = plan.estimated_sdpa_bytes as f64 / (1024.0 * 1024.0),
                estimated_varlen_mib = plan.estimated_varlen_bytes as f64 / (1024.0 * 1024.0),
                memory_probe_performed,
                live_headroom_reported = plan.live_headroom_bytes.is_some(),
                live_headroom_mib = plan.live_headroom_bytes.unwrap_or(0) as f64
                    / (1024.0 * 1024.0),
                allocator_headroom_mib = live_headroom.allocator_available_bytes.unwrap_or(0)
                    as f64
                    / (1024.0 * 1024.0),
                metal_headroom_mib = live_headroom.metal_available_bytes.unwrap_or(0) as f64
                    / (1024.0 * 1024.0),
                "Gemma4 cache-hit prefill route selected"
            );
        }

        let mut attention = None;
        if plan.path == CacheHitPrefillPath::PagedPoolSdpa && graph_backend_available {
            let started = std::time::Instant::now();
            match DenseCacheHitKv::gather_through_paged_pool(
                adapter,
                paged_idx,
                total_ctx,
                seq_len as u32,
            ) {
                Ok(kv) => {
                    // Dense route: no kernel-side window, and the gather has
                    // the retired null placeholders in it, so the window is
                    // applied as an explicit keep-mask. The window is sealed
                    // into `kv` by the gather itself, and `kv`'s K/V fields are
                    // private to the `dense_cache_hit` module, so this arm
                    // cannot hold the placeholders without holding the window
                    // and cannot reach a window-blind kernel at all. Global
                    // groups, and windowed groups whose window cannot bite,
                    // keep the fused causal kernel byte-for-byte.
                    match kv.attention(
                        queries_bhtd,
                        seq_len,
                        cached_prefix_len,
                        GlobalDenseKernel::FusedCausal,
                    ) {
                        Ok(output) => {
                            if report_route {
                                tracing::info!(
                                    target: "mlx_core::inference",
                                    event = "gemma4_cache_hit_prefill_route",
                                    layer = paged_idx,
                                    path = "paged_pool_sdpa",
                                    elapsed_ms = elapsed_ms(started),
                                    "Gemma4 cache-hit prefill graph constructed"
                                );
                            }
                            attention = Some(output);
                        }
                        Err(err) => tracing::warn!(
                            target: "mlx_core::inference",
                            event = "gemma4_cache_hit_prefill_fallback",
                            layer = paged_idx,
                            failed_path = "paged_pool_sdpa",
                            stage = "sdpa",
                            error = %err,
                            "Gemma4 cache-hit SDPA construction failed"
                        ),
                    }
                }
                Err(err) => tracing::warn!(
                    target: "mlx_core::inference",
                    event = "gemma4_cache_hit_prefill_fallback",
                    layer = paged_idx,
                    failed_path = "paged_pool_sdpa",
                    stage = "paged_pool_gather",
                    error = %err,
                    "Gemma4 cache-hit paged-pool gather failed"
                ),
            }
        }

        let try_varlen = graph_backend_available
            && attention.is_none()
            && matches!(
                mode,
                CacheHitPrefillMode::Auto | CacheHitPrefillMode::ForceVarlen
            )
            && matches!(
                plan.path,
                CacheHitPrefillPath::PagedPoolSdpa | CacheHitPrefillPath::PagedVarlen
            );
        if try_varlen {
            let started = std::time::Instant::now();
            let queries_3d = queries_bhtd
                .squeeze(Some(&[0]))?
                .transpose(Some(&[1, 0, 2]))?;
            match adapter.gather_kv_for_prefill_chunk_varlen(
                paged_idx,
                &queries_3d,
                cached_prefix_len,
                1.0,
            ) {
                Ok(output) => {
                    let output = output.astype(x.dtype()?)?;
                    let output = output.transpose(Some(&[1, 0, 2]))?.reshape(&[
                        batch,
                        self.num_heads as i64,
                        seq_len,
                        self.head_dim as i64,
                    ])?;
                    if report_route {
                        tracing::info!(
                            target: "mlx_core::inference",
                            event = "gemma4_cache_hit_prefill_route",
                            layer = paged_idx,
                            path = "paged_attention_varlen",
                            elapsed_ms = elapsed_ms(started),
                            "Gemma4 cache-hit prefill graph constructed"
                        );
                    }
                    attention = Some(output);
                }
                Err(err) => tracing::warn!(
                    target: "mlx_core::inference",
                    event = "gemma4_cache_hit_prefill_fallback",
                    layer = paged_idx,
                    failed_path = "paged_attention_varlen",
                    stage = "graph_construction",
                    error = %err,
                    "Gemma4 cache-hit compact varlen construction failed"
                ),
            }
        }

        // The duplicated-block-row bridge is retained only as an explicit
        // regression/compatibility escape hatch. Production Auto never falls
        // back into its O(query_tokens * block_count) metadata layout.
        let try_legacy =
            attention.is_none() && batch == 1 && mode == CacheHitPrefillMode::ForceLegacy;
        if try_legacy {
            let started = std::time::Instant::now();
            let queries_3d = queries_bhtd
                .squeeze(Some(&[0]))?
                .transpose(Some(&[1, 0, 2]))?;
            match adapter.gather_kv_for_prefill_chunk(
                paged_idx,
                &queries_3d,
                cached_prefix_len,
                1.0,
            ) {
                Ok(output) => {
                    let output = output.astype(x.dtype()?)?;
                    let output = output.transpose(Some(&[1, 0, 2]))?.reshape(&[
                        batch,
                        self.num_heads as i64,
                        seq_len,
                        self.head_dim as i64,
                    ])?;
                    if report_route {
                        tracing::info!(
                            target: "mlx_core::inference",
                            event = "gemma4_cache_hit_prefill_route",
                            layer = paged_idx,
                            path = "paged_attention_legacy",
                            elapsed_ms = elapsed_ms(started),
                            "Gemma4 cache-hit prefill graph constructed"
                        );
                    }
                    attention = Some(output);
                }
                Err(err) => tracing::warn!(
                    target: "mlx_core::inference",
                    event = "gemma4_cache_hit_prefill_fallback",
                    layer = paged_idx,
                    failed_path = "paged_attention_legacy",
                    stage = "graph_construction",
                    error = %err,
                    "Gemma4 cache-hit legacy paged construction failed"
                ),
            }
        }

        if let Some(output) = attention {
            return Ok(output);
        }

        // Last-resort compatibility path. It synchronously materializes the
        // paged K/V pool through the host and therefore must never be the
        // adaptive default.
        let started = std::time::Instant::now();
        // Also dense, and reachable from EVERY mode: this arm runs whenever no
        // earlier arm produced an output, not only when the plan named it, so
        // it needs the same window as the paged-pool SDPA route above. The
        // window-blind `read_kv_range` refuses a sliding group asked for more
        // than its window, so this arm takes the reader that returns the
        // window with the K/V, sealed together in `kv`. It keeps its historical
        // explicit full-causal mask when no window mask is needed.
        let kv = DenseCacheHitKv::read_through_host(adapter, paged_idx, total_ctx)
            .map_err(napi::Error::from_reason)?;
        let output = kv.attention(
            queries_bhtd,
            seq_len,
            cached_prefix_len,
            GlobalDenseKernel::ExplicitCausalMask,
        )?;
        tracing::warn!(
            target: "mlx_core::inference",
            event = "gemma4_cache_hit_prefill_route",
            layer = paged_idx,
            path = "host_read_fallback",
            elapsed_ms = elapsed_ms(started),
            "Gemma4 cache-hit prefill used synchronous host materialization"
        );
        Ok(output)
    }

    /// Forward pass driven by `PagedKVCacheAdapter` for global Gemma4
    /// attention layers.
    ///
    /// Mirrors `Lfm2Attention::forward_paged` but adapted to Gemma4's
    /// quirks:
    /// * Q/K/V are reshaped to `[B, T, H, D]` BEFORE per-head RMSNorm
    ///   (matches `forward`).
    /// * V receives a SCALE-FREE RMSNorm (`mlx_fast_rms_norm` with
    ///   `weight=null`), not a learned-scale norm.
    /// * RoPE dispatches between `Standard` (sliding) and
    ///   `Proportional` (global) — only global layers should call this
    ///   method, but the dispatch is uniform.
    /// * Optional K=V sharing collapses the V projection.
    /// * Attention scale is `1.0` (not `head_dim^-0.5`).
    ///
    /// Caller responsibilities (mirrors LFM2 / Qwen3 helper contracts):
    /// 1. `adapter.record_tokens(suffix)` BEFORE this call so the
    ///    cursor is advanced; `update_keys_values` enforces alignment.
    /// 2. `paged_idx` is the GLOBAL-LAYER ORDINAL into the adapter's
    ///    `LayerKVPool` (NOT the absolute decoder index). The pool is
    ///    sized for the global layer count.
    /// 3. `first_logical_position` is the first token's logical index
    ///    in the FULL request — used both as the RoPE offset and the
    ///    `update_keys_values` write position.
    /// 4. The decoder layer's `input_layernorm` is applied OUTSIDE this
    ///    method so `x` here is already pre-normalized (matches the
    ///    flat path's call site).
    ///
    /// Output: `[1, seq_len, hidden_size]` so the decoder layer's
    /// `apply_ffn_ple_scalar` tail can consume it unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        explicit_prefill_mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let trace_enabled = inference_trace_enabled();

        // 1. Q/K/V projections (matches `forward`).
        let queries = self.q_proj.forward(x)?;
        let keys = self.k_proj.forward(x)?;
        let values = if self.k_is_v {
            keys.clone()
        } else {
            self.v_proj
                .as_ref()
                .ok_or_else(|| Error::from_reason("Gemma4 non-shared V projection"))?
                .forward(x)?
        };

        // 2. Reshape to [B, T, H, D] BEFORE per-head norm (matches `forward`).
        let queries =
            queries.reshape(&[batch, seq_len, self.num_heads as i64, self.head_dim as i64])?;
        let keys = keys.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values = values.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;

        // 3. QKV normalization (Q/K learned-scale, V scale-free).
        let queries = self.q_norm.forward(&queries)?;
        let keys = self.k_norm.forward(&keys)?;
        let values = rms_norm_unscaled(&values, self.v_norm_eps)?;

        // 4. Transpose to [B, H, T, D] BEFORE RoPE (matches `forward`).
        let queries = queries.transpose(Some(&[0, 2, 1, 3]))?;
        let keys = keys.transpose(Some(&[0, 2, 1, 3]))?;
        let values = values.transpose(Some(&[0, 2, 1, 3]))?;

        // 5. Apply RoPE using the request's logical offset.
        let rope_offset = first_logical_position as i32;
        let queries_bhtd = self.rope.forward(&queries, Some(rope_offset))?;
        let keys_bhtd = self.rope.forward(&keys, Some(rope_offset))?;
        let values_bhtd = values;

        // 6. Convert K/V into the paged layout `[num_tokens, n_kv_heads,
        //    head_dim]` expected by `update_keys_values`. Currently
        //    batch=1 so num_tokens = batch * seq_len = seq_len.
        //    [B, H_kv, T, D] -> [B, T, H_kv, D] -> [B*T, H_kv, D]
        let (keys_paged, values_paged) = crate::models::attention_core::paged_kv_layout(
            &keys_bhtd,
            &values_bhtd,
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        )?;

        let write_trace_start = trace_enabled.then(std::time::Instant::now);
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] gemma4 attention_paged_kv_write_start paged_idx={} first_position={} cached_prefix={} seq_len={} batch={} q_heads={} kv_heads={} head_dim={} input_dtype={:?} current_tokens={} blocks={}",
                paged_idx,
                first_logical_position,
                cached_prefix_len,
                seq_len,
                batch,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                x.dtype().ok(),
                adapter.current_token_count(),
                adapter.num_allocated_blocks()
            ));
        }
        adapter
            .update_keys_values_native(
                paged_idx,
                &keys_paged,
                &values_paged,
                first_logical_position,
            )
            .map_err(napi::Error::from_reason)?;
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] gemma4 attention_paged_kv_write_done paged_idx={} first_position={} seq_len={} path=native elapsed_ms={:.1}",
                paged_idx,
                first_logical_position,
                seq_len,
                write_trace_start.map(elapsed_ms).unwrap_or(0.0)
            ));
        }

        // 7. Compute attention output. Gemma4's attention scale is 1.0
        //    (the QK norm handles scaling).
        //
        // Single-token query path (`seq_len == 1`) ALWAYS takes the
        // mask=None branch regardless of `is_prefill` /
        // `cached_prefix_len`. The query is at logical position
        // `first_logical_position` and every key in
        // `[0, first_logical_position + 1)` is at a strictly-earlier
        // (or equal) position, so a causal mask never filters anything
        // out. But MLX dispatches `scaled_dot_product_attention` to
        // different kernels with vs. without an explicit mask, and the
        // mask-bearing kernel uses a different BF16 reduction order.
        // For Gemma4 paged-vs-flat parity at the prefill→decode
        // boundary (split-prefill pass 2 and every decode step) we
        // need the SAME kernel as flat decode (`scaled_dot_product_
        // attention(..., None)` at attention.rs:319) — without this,
        // the K/V written for the last prompt position diverges from
        // the flat cache by a few ULP per layer in BF16, which
        // compounds into an argmax flip on the first decode step.
        let attn_bhtd = if is_prefill && seq_len > 1 {
            if cached_prefix_len == 0 {
                // Fresh multi-token prefill: SDPA over in-flight Q/K/V with
                // internal causal mask — UNLESS an explicit prefill mask is
                // supplied (Gemma 4 unified-vision bidirectional overlay), in
                // which case the boolean keep-mask is applied directly. The
                // explicit-mask kernel differs from the causal kernel in BF16
                // reduction order, so it is taken only when an overlay is
                // actually present (text/SigLIP/31B keep the causal fast path).
                let sdpa_trace_start = trace_enabled.then(std::time::Instant::now);
                if trace_enabled {
                    write_inference_trace(format_args!(
                        "[MLX_TRACE] gemma4 attention_paged_sdpa_causal_start paged_idx={} seq_len={} cached_prefix=0 explicit_mask={}",
                        paged_idx,
                        seq_len,
                        explicit_prefill_mask.is_some()
                    ));
                }
                let out = if let Some(mask) = explicit_prefill_mask {
                    scaled_dot_product_attention(
                        &queries_bhtd,
                        &keys_bhtd,
                        &values_bhtd,
                        1.0,
                        Some(mask),
                    )?
                } else {
                    scaled_dot_product_attention_causal(
                        &queries_bhtd,
                        &keys_bhtd,
                        &values_bhtd,
                        1.0,
                    )?
                };
                if trace_enabled {
                    write_inference_trace(format_args!(
                        "[MLX_TRACE] gemma4 attention_paged_sdpa_causal_done paged_idx={} seq_len={} elapsed_ms={:.1}",
                        paged_idx,
                        seq_len,
                        sdpa_trace_start.map(elapsed_ms).unwrap_or(0.0)
                    ));
                }
                out
            } else {
                self.forward_paged_cache_hit_prefill(
                    x,
                    &queries_bhtd,
                    adapter,
                    paged_idx,
                    cached_prefix_len,
                )?
            }
        } else {
            let total_ctx = adapter.current_token_count();
            self.forward_paged_single_token_attention(
                x,
                &queries_bhtd,
                adapter,
                paged_idx,
                total_ctx,
            )?
        };

        // 8. Output: [B, H, T, D] -> [B, T, H*D] -> projection.
        let output = attn_bhtd.transpose(Some(&[0, 2, 1, 3]))?;
        let output = output.reshape(&[batch, seq_len, (self.num_heads * self.head_dim) as i64])?;
        self.o_proj.forward(&output)
    }

    /// One graph-native decode forward for a uniform scheduler wave.
    ///
    /// Every row owns an independent absolute position and block table, but
    /// projections, normalization, RoPE, paged K/V write, attention, and the
    /// output projection each execute once over `[N,1,H]`.
    pub(crate) fn forward_paged_batched(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if rows.is_empty()
            || shape.as_ref().len() != 3
            || shape[0] != rows.len() as i64
            || shape[1] != 1
        {
            return Err(Error::from_reason(format!(
                "Gemma4Attention::forward_paged_batched expects [N,1,H] for {} rows, got {:?}",
                rows.len(),
                shape.as_ref()
            )));
        }

        let batch = rows.len() as i64;
        let offsets = rows
            .iter()
            .map(|&(seq_id, position)| {
                i32::try_from(position).map_err(|_| {
                    Error::from_reason(format!(
                        "Gemma4 batched decode sequence {seq_id} position {position} exceeds i32::MAX"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let offsets = MxArray::from_int32(&offsets, &[batch])?;
        let seq_ids = rows.iter().map(|&(seq_id, _)| seq_id).collect::<Vec<_>>();

        let queries = self.q_proj.forward(x)?.reshape(&[
            batch,
            1,
            self.num_heads as i64,
            self.head_dim as i64,
        ])?;
        let queries = self
            .q_norm
            .forward(&queries)?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let queries = self.rope.forward_with_offsets(&queries, &offsets)?;

        let keys = self.k_proj.forward(x)?.reshape(&[
            batch,
            1,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values = if self.k_is_v {
            keys.clone()
        } else {
            self.v_proj
                .as_ref()
                .ok_or_else(|| Error::from_reason("Gemma4 non-shared V projection"))?
                .forward(x)?
                .reshape(&[batch, 1, self.num_kv_heads as i64, self.head_dim as i64])?
        };
        let keys = self.k_norm.forward(&keys)?.transpose(Some(&[0, 2, 1, 3]))?;
        let keys = self.rope.forward_with_offsets(&keys, &offsets)?;
        let values = rms_norm_unscaled(&values, self.v_norm_eps)?.transpose(Some(&[0, 2, 1, 3]))?;

        let queries = queries.squeeze(Some(&[2]))?;
        let keys = keys.squeeze(Some(&[2]))?;
        let values = values.squeeze(Some(&[2]))?;
        adapter
            .update_keys_values_native_batched(paged_idx, &keys, &values, rows)
            .map_err(Error::from_reason)?;
        let attended = adapter
            .gather_kv_for_decode_graph_batched(paged_idx, &queries, &seq_ids, 1.0, 1.0)
            .map_err(Error::from_reason)?
            .astype(x.dtype()?)?
            .reshape(&[batch, 1, (self.num_heads * self.head_dim) as i64])?;
        self.o_proj.forward(&attended)
    }

    /// Packed variable-length verifier queries. The caller constructs one
    /// offset array for the complete model traversal; KV-shared layers project
    /// only queries and read the anchor layer's already-written physical slots.
    pub(crate) fn forward_paged_ragged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        paged_idx: u32,
        rows: &[PagedRaggedRow],
        offsets: &MxArray,
        shared_kv: bool,
    ) -> Result<MxArray> {
        let batch = rows
            .iter()
            .try_fold(0i64, |n, row| n.checked_add(i64::from(row.query_len)))
            .ok_or_else(|| Error::from_reason("Gemma4 ragged query count overflow"))?;
        if rows.is_empty()
            || rows.iter().any(|r| r.query_len == 0)
            || x.ndim()? != 3
            || x.shape_at(0)? != batch
            || x.shape_at(1)? != 1
            || offsets.ndim()? != 1
            || offsets.shape_at(0)? != batch
        {
            return Err(Error::from_reason(
                "Gemma4 ragged queries/offsets do not match row lengths",
            ));
        }
        let queries = self.q_proj.forward(x)?.reshape(&[
            batch,
            1,
            self.num_heads as i64,
            self.head_dim as i64,
        ])?;
        let queries = self
            .q_norm
            .forward(&queries)?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let queries = self.rope.forward_with_offsets(&queries, offsets)?;

        if !shared_kv {
            let keys = self.k_proj.forward(x)?.reshape(&[
                batch,
                1,
                self.num_kv_heads as i64,
                self.head_dim as i64,
            ])?;
            let values = if self.k_is_v {
                keys.clone()
            } else {
                self.v_proj
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Gemma4 non-shared V projection"))?
                    .forward(x)?
                    .reshape(&[batch, 1, self.num_kv_heads as i64, self.head_dim as i64])?
            };
            let keys = self.k_norm.forward(&keys)?.transpose(Some(&[0, 2, 1, 3]))?;
            let keys = self.rope.forward_with_offsets(&keys, offsets)?;
            let values =
                rms_norm_unscaled(&values, self.v_norm_eps)?.transpose(Some(&[0, 2, 1, 3]))?;

            let keys = keys.squeeze(Some(&[2]))?;
            let values = values.squeeze(Some(&[2]))?;
            adapter
                .update_keys_values_native_ragged(paged_idx, &keys, &values, rows)
                .map_err(Error::from_reason)?;
        }
        let queries = queries.squeeze(Some(&[2]))?;
        let attended = adapter
            .gather_kv_for_ragged_graph(paged_idx, &queries, rows, 1.0, 1.0)
            .map_err(Error::from_reason)?
            .astype(x.dtype()?)?
            .reshape(&[batch, 1, (self.num_heads * self.head_dim) as i64])?;
        self.o_proj.forward(&attended)
    }

    // ========== Weight setters ==========

    /// Forward pass for KV-shared layers whose anchor is a global layer
    /// routed through the paged adapter.
    ///
    /// Only Q is computed; K and V are consumed directly from the anchor's
    /// paged slot (already RoPE-applied since the anchor wrote them
    /// post-RoPE during its own `forward_paged` call).
    ///
    /// Caller responsibilities:
    /// 1. `cache_offset` is the RoPE offset for the queries — equal to
    ///    the anchor's logical position when the anchor processed the
    ///    same chunk (i.e. `first_logical_position` for prefill,
    ///    `current_token_count - 1` for decode).
    /// 2. `total_ctx` is the number of K/V tokens available in the
    ///    anchor's paged slot. For prefill of a fresh suffix this is
    ///    `cached_prefix_len + seq_len`; for decode it is the live
    ///    token count.
    ///
    /// Output: `[1, seq_len, hidden_size]`, ready for the decoder
    /// layer's `apply_ffn_ple_scalar` tail.
    pub fn forward_paged_shared(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        anchor_paged_idx: u32,
        cache_offset: i32,
        total_ctx: u32,
        is_prefill: bool,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        // Q-only path (mirrors flat `forward_shared`).
        let queries = self.q_proj.forward(x)?;
        let queries =
            queries.reshape(&[batch, seq_len, self.num_heads as i64, self.head_dim as i64])?;
        let queries = self.q_norm.forward(&queries)?;
        let queries = queries.transpose(Some(&[0, 2, 1, 3]))?;
        let queries_bhtd = self.rope.forward(&queries, Some(cache_offset))?;

        // SDPA. Same scale=1.0 as `forward_paged`. For cache-hit suffix
        // prefill, prefer the on-GPU paged prefill helper and fall back to
        // materialized K/V only if the bridge rejects this shape/request. For
        // decode (seq_len == 1), dispatch the on-GPU decode helper — every
        // cached key is at a strictly earlier position, so mask=None is
        // implicit.
        let attn_bhtd = if is_prefill && seq_len > 1 {
            let cached_prefix_len = total_ctx
                .checked_sub(seq_len as u32)
                .ok_or_else(|| Error::from_reason("forward_paged_shared: total_ctx < seq_len"))?;
            self.forward_paged_cache_hit_prefill(
                x,
                &queries_bhtd,
                adapter,
                anchor_paged_idx,
                cached_prefix_len,
            )?
        } else {
            self.forward_paged_single_token_attention(
                x,
                &queries_bhtd,
                adapter,
                anchor_paged_idx,
                total_ctx,
            )?
        };

        // Output projection.
        let output = attn_bhtd.transpose(Some(&[0, 2, 1, 3]))?;
        let output = output.reshape(&[batch, seq_len, (self.num_heads * self.head_dim) as i64])?;
        self.o_proj.forward(&output)
    }

    /// Batched query-only decode for a KV-shared layer. The anchor layer has
    /// already written every row into this group's pool earlier in the model
    /// traversal, so this dispatch only computes Q and reuses the same
    /// request-local block tables.
    pub(crate) fn forward_paged_shared_batched(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        anchor_paged_idx: u32,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if rows.is_empty()
            || shape.as_ref().len() != 3
            || shape[0] != rows.len() as i64
            || shape[1] != 1
        {
            return Err(Error::from_reason(format!(
                "Gemma4Attention::forward_paged_shared_batched expects [N,1,H] for {} rows, got {:?}",
                rows.len(),
                shape.as_ref()
            )));
        }
        let batch = rows.len() as i64;
        let offsets = rows
            .iter()
            .map(|&(seq_id, position)| {
                i32::try_from(position).map_err(|_| {
                    Error::from_reason(format!(
                        "Gemma4 shared batched decode sequence {seq_id} position {position} exceeds i32::MAX"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let offsets = MxArray::from_int32(&offsets, &[batch])?;
        let seq_ids = rows.iter().map(|&(seq_id, _)| seq_id).collect::<Vec<_>>();
        let queries = self.q_proj.forward(x)?.reshape(&[
            batch,
            1,
            self.num_heads as i64,
            self.head_dim as i64,
        ])?;
        let queries = self
            .q_norm
            .forward(&queries)?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let queries = self
            .rope
            .forward_with_offsets(&queries, &offsets)?
            .squeeze(Some(&[2]))?;
        let attended = adapter
            .gather_kv_for_decode_graph_batched(anchor_paged_idx, &queries, &seq_ids, 1.0, 1.0)
            .map_err(Error::from_reason)?
            .astype(x.dtype()?)?
            .reshape(&[batch, 1, (self.num_heads * self.head_dim) as i64])?;
        self.o_proj.forward(&attended)
    }

    // ========== Test-only weight getters ==========
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn q_proj_weight(&self) -> MxArray {
        self.q_proj.get_weight()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn k_proj_weight(&self) -> MxArray {
        self.k_proj.get_weight()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn v_proj_weight_opt(&self) -> Option<MxArray> {
        self.v_proj.as_ref().map(|p| p.get_weight())
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn o_proj_weight(&self) -> MxArray {
        self.o_proj.get_weight()
    }
    /// The quantization modes of (q, k, o): `None` for a dense projection.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn proj_modes(&self) -> [Option<String>; 3] {
        let mode = |proj: &LinearProj| match proj {
            LinearProj::Quantized(ql) => Some(ql.mode().to_string()),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        };
        [mode(&self.q_proj), mode(&self.k_proj), mode(&self.o_proj)]
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn q_norm_weight(&self) -> MxArray {
        self.q_norm.get_weight()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn k_norm_weight(&self) -> MxArray {
        self.k_norm.get_weight()
    }

    pub fn set_q_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        self.q_proj.set_weight(w, "q_proj")
    }
    pub fn set_k_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        self.k_proj.set_weight(w, "k_proj")
    }
    pub fn set_v_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        if let Some(ref mut vp) = self.v_proj {
            vp.set_weight(w, "v_proj")
        } else {
            // k_is_v mode: v_proj doesn't exist, ignore silently
            Ok(())
        }
    }
    pub fn set_o_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        self.o_proj.set_weight(w, "o_proj")
    }
    pub fn set_q_proj_bias(&mut self, b: Option<&MxArray>) -> Result<()> {
        self.q_proj.set_bias(b, "q_proj")
    }
    pub fn set_k_proj_bias(&mut self, b: Option<&MxArray>) -> Result<()> {
        self.k_proj.set_bias(b, "k_proj")
    }
    pub fn set_v_proj_bias(&mut self, b: Option<&MxArray>) -> Result<()> {
        if let Some(ref mut vp) = self.v_proj {
            vp.set_bias(b, "v_proj")
        } else {
            Ok(())
        }
    }
    pub fn set_o_proj_bias(&mut self, b: Option<&MxArray>) -> Result<()> {
        self.o_proj.set_bias(b, "o_proj")
    }
    pub fn set_q_norm_weight(&mut self, w: &MxArray) -> Result<()> {
        self.q_norm.set_weight(w)
    }
    pub fn set_k_norm_weight(&mut self, w: &MxArray) -> Result<()> {
        self.k_norm.set_weight(w)
    }

    // ========== Quantized setters ==========

    pub fn set_quantized_q_proj(&mut self, ql: QuantizedLinear) {
        self.q_proj.set_quantized(ql);
    }
    pub fn set_quantized_k_proj(&mut self, ql: QuantizedLinear) {
        self.k_proj.set_quantized(ql);
    }
    pub fn set_quantized_v_proj(&mut self, ql: QuantizedLinear) {
        if let Some(ref mut vp) = self.v_proj {
            vp.set_quantized(ql);
        }
    }
    pub fn set_quantized_o_proj(&mut self, ql: QuantizedLinear) {
        self.o_proj.set_quantized(ql);
    }
}
